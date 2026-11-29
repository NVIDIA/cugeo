# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in live-GPU qualification for metadata-complete raster writes."""

from __future__ import annotations

import ctypes as ct
import dataclasses
import itertools
import json
import os
import pathlib
import sys
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster._ffi.errors import ErrorCode, error_record
from cugeo.raster.io._abi import _typed_library
from cugeo.raster.io._writer import _marshal_creation, _creation_items, _native_device_write_source, _native_write_source
from cugeo.raster._ffi.structures import _WriterSessionOptions, _RasterWriteReceiptV1
from python_tests.cuda_stream_gate import StreamGate
from python_tests.test_writer_session import geotiff_cast_cases


RUN_GPU = os.environ.get("CUGEO_RASTER_RUN_RASTER_WRITE_GPU") == "1"


_CUDA_ERROR_NOT_READY = 600
_CUDA_EVENT_DISABLE_TIMING = 2
_POISON = 0xA5
_RELEASE_BOUND_SECONDS = 2.0
_WRITE_ENTRY = "cugeo_raster_writer_session_write"


class _CudaRuntime:
    def __init__(self) -> None:
        self.lib = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", "libcudart.so"))
        self.driver = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDA_DRIVER", "libcuda.so.1"))
        for name, argtypes in {
            "cudaSetDevice": [ct.c_int],
            "cudaStreamCreateWithFlags": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cudaStreamDestroy": [ct.c_void_p],
            "cudaStreamSynchronize": [ct.c_void_p],
            "cudaMalloc": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cudaFree": [ct.c_void_p],
            "cudaHostAlloc": [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint],
            "cudaFreeHost": [ct.c_void_p],
            "cudaMemsetAsync": [ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_void_p],
            "cudaMemcpyAsync": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p],
            "cudaEventCreateWithFlags": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cudaEventRecord": [ct.c_void_p, ct.c_void_p],
            "cudaEventQuery": [ct.c_void_p],
            "cudaEventDestroy": [ct.c_void_p],
        }.items():
            getattr(self.lib, name).argtypes = argtypes
            getattr(self.lib, name).restype = ct.c_int
        self._check(self.lib.cudaSetDevice(0), "cudaSetDevice")
        stream = ct.c_void_p()
        self._check(
            self.lib.cudaStreamCreateWithFlags(ct.byref(stream), 1),
            "cudaStreamCreateWithFlags",
        )
        self.ptr = int(stream.value)

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code != 0:
            raise RuntimeError(f"{operation} failed with CUDA status {code}")

    def close(self) -> None:
        if self.ptr:
            self._check(
                self.lib.cudaStreamDestroy(ct.c_void_p(self.ptr)),
                "cudaStreamDestroy",
            )
            self.ptr = 0


class _CudaArray:
    """Device copy of `source`, ready on `runtime.ptr`, the stream its CUDA Array Interface names.

    The upload is a `cudaMemcpyAsync` from pinned staging on `runtime.ptr`; `uploaded`
    completes with it. With `held`, the device memory holds `_POISON` bytes and the upload
    waits behind a `StreamGate` that `release` opens, so the upload stays pending until the
    test releases it. `close` releases, drains the stream and frees everything, raising every
    failure once it has attempted each step.
    """

    def __init__(
        self, runtime: _CudaRuntime, source: np.ndarray, *, held: bool = False
    ) -> None:
        self.runtime = runtime
        self.source = np.ascontiguousarray(source)
        self.ptr = 0
        self.staging = 0
        self.gate: StreamGate | None = None
        self.uploaded = 0
        try:
            self._upload(held)
        except BaseException as error:
            try:
                self.close()
            except RuntimeError as cleanup:
                error.add_note(f"cleanup after the failed upload also failed: {cleanup}")
            raise

    def _upload(self, held: bool) -> None:
        runtime = self.runtime
        stream = ct.c_void_p(runtime.ptr)
        nbytes = self.source.nbytes
        pointer = ct.c_void_p()
        runtime._check(runtime.lib.cudaMalloc(ct.byref(pointer), nbytes), "cudaMalloc")
        self.ptr = int(pointer.value)
        staging = ct.c_void_p()
        runtime._check(runtime.lib.cudaHostAlloc(ct.byref(staging), nbytes, 0), "cudaHostAlloc")
        self.staging = int(staging.value)
        ct.memmove(self.staging, self.source.ctypes.data, nbytes)
        if held:
            runtime._check(
                runtime.lib.cudaMemsetAsync(ct.c_void_p(self.ptr), _POISON, nbytes, stream),
                "cudaMemsetAsync",
            )
            runtime._check(runtime.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")
            self.gate = StreamGate(runtime.lib, runtime.driver, runtime)
        runtime._check(
            runtime.lib.cudaMemcpyAsync(
                ct.c_void_p(self.ptr), ct.c_void_p(self.staging), nbytes, 1, stream
            ),
            "cudaMemcpyAsync(host-to-device)",
        )
        if not held:
            runtime._check(runtime.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")
        event = ct.c_void_p()
        runtime._check(
            runtime.lib.cudaEventCreateWithFlags(
                ct.byref(event), _CUDA_EVENT_DISABLE_TIMING
            ),
            "cudaEventCreateWithFlags",
        )
        self.uploaded = int(event.value)
        runtime._check(
            runtime.lib.cudaEventRecord(ct.c_void_p(self.uploaded), stream),
            "cudaEventRecord",
        )

    def pending(self) -> bool:
        return (
            self.runtime.lib.cudaEventQuery(ct.c_void_p(self.uploaded))
            == _CUDA_ERROR_NOT_READY
        )

    def release(self) -> None:
        if self.gate is not None:
            self.gate.open()

    @property
    def __cuda_array_interface__(self) -> dict[str, object]:
        return {
            "version": 3,
            "shape": ((self.source.shape[2], *self.source.shape[:2])
                      if self.source.ndim == 3 else self.source.shape),
            "typestr": self.source.dtype.str,
            "data": (self.ptr, False),
            "strides": ((self.source.strides[2], *self.source.strides[:2])
                        if self.source.ndim == 3 else None),
            "stream": self.runtime.ptr,
        }

    def close(self) -> None:
        failures = []
        if self.gate is not None:
            gate, self.gate = self.gate, None
            try:
                gate.close()
            except RuntimeError as error:
                failures.append(str(error))
        lib = self.runtime.lib
        steps = [(lib.cudaStreamSynchronize, self.runtime.ptr, "cudaStreamSynchronize")]
        if self.uploaded:
            steps.append((lib.cudaEventDestroy, self.uploaded, "cudaEventDestroy"))
        if self.ptr:
            steps.append((lib.cudaFree, self.ptr, "cudaFree"))
        if self.staging:
            steps.append((lib.cudaFreeHost, self.staging, "cudaFreeHost(staging)"))
        self.uploaded = self.ptr = self.staging = 0
        failures += [
            f"{operation} failed with CUDA status {code}"
            for function, handle, operation in steps
            if (code := function(ct.c_void_p(handle))) != 0
        ]
        if failures:
            raise RuntimeError("; ".join(failures))


class _CudaStridedArray(_CudaArray):
    def __init__(self, runtime, pixels, layout, *, held=False):
        count, height, width = pixels.shape
        shape = (count, height, width)
        if layout == "bsq":
            backing = np.empty(shape, pixels.dtype)
            view = backing
        elif layout == "bip":
            backing = np.zeros((height + 1, width, count), pixels.dtype)
            view = backing[:height].transpose(2, 0, 1)
        elif layout == "bil":
            backing = np.empty((height, count, width), pixels.dtype)
            view = backing.transpose(1, 0, 2)
        elif layout == "padded-bip":
            backing = np.zeros((height + 2, width + 4, count), pixels.dtype)
            view = backing[1:height + 1, 2:width + 2].transpose(2, 0, 1)
        elif layout == "padded-bil":
            backing = np.zeros((height + 2, count + 2, width + 4), pixels.dtype)
            view = backing[1:height + 1, 1:count + 1, 2:width + 2].transpose(1, 0, 2)
        else:
            step = (2, 2, 3) if layout == "stepped" else (1, 1, 1)
            backing = np.zeros(tuple(n * s + 4 for n, s in zip(shape, step)), pixels.dtype)
            view = backing[1:1 + count * step[0]:step[0],
                           1:1 + height * step[1]:step[1],
                           2:2 + width * step[2]:step[2]]
        view[...] = pixels
        self.view_shape, self.view_strides = view.shape, view.strides
        self.offset = view.ctypes.data - backing.ctypes.data
        super().__init__(runtime, backing, held=held)

    @property
    def __cuda_array_interface__(self):
        return dict(version=3, shape=self.view_shape, strides=self.view_strides,
                    typestr=self.source.dtype.str, data=(self.ptr + self.offset, False),
                    stream=self.runtime.ptr)


def _assert_gdal_samples(test, path, expected):
    from osgeo import gdal
    test.assertEqual(gdal.__version__, "3.8.4")
    dataset = gdal.Open(str(path))
    test.assertIsNotNone(dataset)
    actual = dataset.ReadAsArray()
    expected = expected[0] if len(expected) == 1 else expected
    np.testing.assert_array_equal(actual, expected)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertEqual(actual.tobytes(), expected.tobytes())
    if path.suffix == ".tif":
        test.assertEqual(dataset.GetMetadata("IMAGE_STRUCTURE").get("INTERLEAVE"),
                         "PIXEL" if dataset.RasterCount > 1 else "BAND")


def _write_held_source(
    path: pathlib.Path,
    source: _CudaArray,
    profile: cugeo.raster.RasterWriteProfile,
    runtime: _CudaRuntime,
) -> dict[str, bool]:
    """Write `source`, whose upload is held, and release it from inside the native write.

    A releaser thread starts when the native write is entered. It releases the upload once
    the native write returns or has run for `_RELEASE_BOUND_SECONDS`, whichever comes first.
    A writer ordered after the upload cannot return before the release, so the bound only
    keeps it from waiting forever. A writer that reads the source out of order reads
    `_POISON`, unless its first read comes later than the bound after entry. Returns whether
    the native write was entered, whether it returned while the upload was held, and whether
    the upload was pending at release.
    """
    observed = {"entered": False}

    def held_execute(*arguments: object) -> int:
        returned = threading.Event()

        def releaser() -> None:
            returned.wait(_RELEASE_BOUND_SECONDS)
            observed["returned_while_held"] = returned.is_set()
            observed["pending_at_release"] = source.pending()
            source.release()

        observed["entered"] = True
        thread = threading.Thread(target=releaser)
        thread.start()
        try:
            return execute(*arguments)
        finally:
            returned.set()
            thread.join()

    try:
        library = _typed_library()
        execute = getattr(library, _WRITE_ENTRY)
        with mock.patch.object(library, _WRITE_ENTRY, held_execute):
            with cugeo.raster.open(path, "w", profile=profile) as writer:
                writer.write(source, indexes=1 if source.source.ndim == 2 else None, stream=runtime)
    finally:
        source.release()
    return observed


def _colors(count: int) -> tuple[str, ...]:
    if count == 1:
        return ("gray",)
    colors = ["red", "green", "blue"]
    if count >= 4:
        colors.append("alpha")
    if count == 5:
        colors.append("undefined")
    return tuple(colors)


def _pixels(dtype: str, count: int) -> np.ndarray:
    shape = (35, 47) if count == 1 else (35, 47, count)
    values = np.arange(np.prod(shape), dtype=np.uint64).reshape(shape)
    if dtype == "uint8":
        result = ((values * 17 + 3) % 251).astype(np.uint8)
    elif dtype == "uint16":
        result = ((values * 1009 + 23) % 65521).astype(np.uint16)
    else:
        result = (values.astype(np.float32) * np.float32(0.125) - 50).astype(np.float32)
    result.reshape(-1)[0] = -9999 if dtype == "float32" else np.iinfo(result.dtype).max
    return result


def _rpc() -> tuple[float, ...]:
    values = [0.0] * 92
    values[0:2] = [-1.0, -1.0]
    values[2:4] = [-0.5, -0.5]
    values[7:12] = [1.0] * 5
    values[14] = values[32] = values[53] = values[72] = 1.0
    return tuple(values)


def _profile(
    driver: str,
    dtype: str,
    count: int,
    compression: str,
    layout: str,
    bigtiff: str,
    *,
    rpc: bool = False,
) -> cugeo.raster.RasterWriteProfile:
    return cugeo.raster.RasterWriteProfile(
        driver=driver,
        width=47,
        height=35,
        count=count,
        dtype=dtype,
        transform=cugeo.raster.Affine(10, 0, 590590, 0, -10, 5790520),
        crs=cugeo.raster.CRS.from_epsg(32631),
        pixel_interpretation="area",
        nodata=-9999 if dtype == "float32" else float(np.iinfo(dtype).max),
        colorinterp=_colors(count),
        scales=tuple(0.25 + index for index in range(count)),
        offsets=tuple(-2.5 + index for index in range(count)),
        rpcs=cugeo.raster.rpc.RPC._from_native(_rpc()) if rpc else None,
        compression=compression,
        block_shape=(16, 16) if layout == "tiles" else None,
        rows_per_strip=(None if driver == "nvJPEG2000" else 7) if layout == "strips" else None,
        bigtiff=None if driver == "nvJPEG2000" else bigtiff,
    )


def _external_pixels(path: pathlib.Path, root: pathlib.Path) -> bytes:
    raw = root / f"{path.stem}.bin"
    completed = subprocess.run(
        [
            "gdal_translate",
            "-q",
            "-of",
            "ENVI",
            "-co",
            "INTERLEAVE=BIP",
            str(path),
            str(raw),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        raise AssertionError(completed.stderr)
    return raw.read_bytes()


def _gdal_info(path: pathlib.Path) -> dict[str, object]:
    completed = subprocess.run(
        ["gdalinfo", "-json", str(path)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        raise AssertionError(completed.stderr)
    return json.loads(completed.stdout)


@unittest.skipUnless(RUN_GPU, "set CUGEO_RASTER_RUN_RASTER_WRITE_GPU=1 on a CUDA host")
class RasterWriteGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cuda = _CudaRuntime()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.cuda.close()

    def test_jpeg2000_execution_defaults_complete_before_source_release(self):
        """On demand: CUDA JP2 encoding accepts defaults without a CuPy provider."""
        expected = _pixels("uint16", 1)
        with tempfile.TemporaryDirectory() as directory:
            for stream in (0, 1, 2):
                with self.subTest(stream=stream):
                    path = pathlib.Path(directory) / f"default-{stream}.jp2"
                    source = _CudaArray(self.cuda, expected)
                    self.addCleanup(source.close)
                    writer = cugeo.raster.open(path, "w", driver="nvJPEG2000",
                                              width=47, height=35, count=1, dtype="uint16")
                    try:
                        with mock.patch.dict(sys.modules, {"cupy": None}):
                            writer.write(source, indexes=1, stream=stream)
                        source.close()
                        writer.close()
                        self.assertEqual(writer.receipt.backend, "nvjpeg2000")
                        _assert_gdal_samples(self, path, expected)
                    finally:
                        writer.abort()
                        source.close()

    def test_pinned_host_sources_refused_by_public_and_native_writer(self):
        """Device writer preflight rejects registered host memory without consuming the session."""
        expected = (np.arange(3)[:, None, None] * 10000
                    + np.arange(11)[None, :, None] * 100
                    + np.arange(19)[None, None, :]).astype(np.uint16)
        source = _CudaStridedArray(self.cuda, expected, "bil")
        self.addCleanup(source.close)
        library = _typed_library()
        self.cuda.driver.cuMemGetAddressRange_v2.argtypes = [
            ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_size_t), ct.c_uint64]
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for flags, driver in itertools.product((0, 2), ("GTiff", "nvJPEG2000")):
                with self.subTest(flags=flags, driver=driver):
                    pointer = ct.c_void_p()
                    self.cuda._check(self.cuda.lib.cudaHostAlloc(
                        ct.byref(pointer), source.source.nbytes, flags), "cudaHostAlloc")
                    try:
                        ct.memmove(pointer, source.source.ctypes.data, source.source.nbytes)
                        interface = dict(source.__cuda_array_interface__, data=(pointer.value, False))
                        pinned = type("PinnedSource", (), {"__cuda_array_interface__": interface})()
                        base, capacity = ct.c_uint64(), ct.c_size_t()
                        self.cuda._check(self.cuda.driver.cuMemGetAddressRange_v2(
                            ct.byref(base), ct.byref(capacity), pointer.value), "cuMemGetAddressRange")
                        for mode in ("public", "native"):
                            path = root / f"host-{flags}-{driver}-{mode}"
                            path.write_bytes(b"prior output")
                            writer = cugeo.raster.open(path, "w", driver=driver, width=19,
                                                       height=11, count=3, dtype="uint16")
                            try:
                                if mode == "public":
                                    with self.assertRaises(ValueError) as failure:
                                        writer.write(pinned, stream=self.cuda)
                                    self.assertEqual(failure.exception.code, 1)
                                else:
                                    native, _ = _native_device_write_source(pinned)
                                    error = error_record()
                                    status = library.cugeo_raster_writer_session_write(
                                        writer._handle, ct.byref(native), capacity.value,
                                        self.cuda.ptr, ct.byref(error))
                                    self.assertEqual(status, 1, bytes(error.message))
                                self.assertFalse(writer.closed)
                                self.assertIsNone(writer.receipt)
                                self.assertEqual(path.read_bytes(), b"prior output")
                                writer.write(source, stream=self.cuda)
                                writer.close()
                                _assert_gdal_samples(self, path, expected)
                            finally:
                                writer.abort()
                    finally:
                        self.cuda._check(self.cuda.lib.cudaFreeHost(pointer), "cudaFreeHost")
            self.assertFalse(any(p.name.startswith(".cugeo-raster-") for p in root.iterdir()))

    def test_foreign_context_writer_source_keeps_invalid_argument(self):
        driver = self.cuda.driver
        driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        current, foreign, pointer = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
        self.cuda._check(driver.cuCtxGetCurrent(ct.byref(current)), "cuCtxGetCurrent")
        self.cuda._check(driver.cuCtxCreate_v2(ct.byref(foreign), 0, 0), "cuCtxCreate")
        try:
            self.cuda._check(self.cuda.lib.cudaMalloc(ct.byref(pointer), 120), "cudaMalloc")
            self.cuda._check(driver.cuCtxSetCurrent(current), "cuCtxSetCurrent")
            source = type("ForeignSource", (), {"__cuda_array_interface__": dict(
                version=3, shape=(3, 4, 10), typestr="|u1", data=(pointer.value, False),
                strides=(1, 30, 3), stream=None)})()
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "foreign.tif"
                path.write_bytes(b"prior output")
                writer = cugeo.raster.open(path, "w", driver="GTiff", width=10,
                                           height=4, count=3, dtype="uint8")
                try:
                    with self.assertRaises(ValueError) as failure:
                        writer.write(source, stream=self.cuda)
                    self.assertEqual(failure.exception.code, 1)
                    native, _ = _native_device_write_source(source)
                    error = error_record()
                    self.assertEqual(_typed_library().cugeo_raster_writer_session_write(
                        writer._handle, ct.byref(native), 120, self.cuda.ptr,
                        ct.byref(error)), 1, bytes(error.message))
                    self.assertFalse(writer.closed)
                    self.assertEqual(path.read_bytes(), b"prior output")
                finally:
                    writer.abort()
        finally:
            self.cuda._check(driver.cuCtxSetCurrent(foreign), "cuCtxSetCurrent")
            if pointer:
                self.cuda._check(self.cuda.lib.cudaFree(pointer), "cudaFree")
            self.cuda._check(driver.cuCtxSetCurrent(current), "cuCtxSetCurrent")
            self.cuda._check(driver.cuCtxDestroy_v2(foreign), "cuCtxDestroy")

    def test_strided_source_layouts_context_explicit_close_and_native(self):
        """On demand: writer/array contracts preserve CHW pixels and expose packing costs."""
        expected = (np.arange(3)[:, None, None] * 10000
                    + np.arange(11)[None, :, None] * 100
                    + np.arange(19)[None, None, :]).astype(np.uint16)
        library = _typed_library()
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for driver, layout, mode in itertools.product(
                ("GTiff", "nvJPEG2000"),
                ("bip", "bsq", "bil", "padded-bip", "padded-bsq", "padded-bil", "stepped"),
                ("context", "explicit-close", "native"),
            ):
                with self.subTest(driver=driver, layout=layout, mode=mode):
                    source = _CudaStridedArray(self.cuda, expected, layout)
                    path = root / f"{driver}-{layout}-{mode}.{'tif' if driver == 'GTiff' else 'jp2'}"
                    path.write_bytes(b"prior output")
                    profile = cugeo.raster.RasterWriteProfile(
                        driver=driver, width=19, height=11, count=3, dtype="uint16",
                        colorinterp=("red", "green", "blue"),
                    )
                    try:
                        if mode == "context":
                            with cugeo.raster.open(path, "w", profile=profile) as writer:
                                writer.write(source, stream=self.cuda)
                            receipt = writer.receipt
                        else:
                            writer = cugeo.raster.open(path, "w", profile=profile)
                            try:
                                if mode == "native":
                                    native, _ = _native_device_write_source(source)
                                    error = error_record()
                                    native.extent_bytes -= 1
                                    status = library.cugeo_raster_writer_session_write(
                                        writer._handle, ct.byref(native), source.source.nbytes,
                                        self.cuda.ptr, ct.byref(error))
                                    self.assertEqual(status, 3, bytes(error.message))
                                    self.assertFalse(writer.closed)
                                    if source.offset:
                                        native.extent_bytes = source.source.nbytes
                                        status = library.cugeo_raster_writer_session_write(
                                            writer._handle, ct.byref(native), source.source.nbytes,
                                            self.cuda.ptr, ct.byref(error))
                                        self.assertEqual(status, 3, bytes(error.message))
                                        self.assertFalse(writer.closed)
                                    native.extent_bytes = source.source.nbytes - source.offset
                                    status = library.cugeo_raster_writer_session_write(
                                        writer._handle, ct.byref(native), source.source.nbytes,
                                        self.cuda.ptr, ct.byref(error))
                                    self.assertEqual(status, 0, bytes(error.message))
                                else:
                                    self.assertIsNone(writer.write(source, stream=self.cuda))
                                self.assertEqual(path.read_bytes(), b"prior output")
                                self.cuda._check(self.cuda.lib.cudaMemsetAsync(
                                    source.ptr, 0, source.source.nbytes, self.cuda.ptr), "reuse source")
                                source.close()
                                writer.close()
                                receipt = writer.receipt
                            finally:
                                writer.abort()
                        packed = layout == "stepped" or (driver == "GTiff" and layout != "bip")
                        self.assertEqual(receipt.layout_conversion_bytes, expected.nbytes if packed else 0)
                        self.assertEqual(receipt.device_to_device_bytes, expected.nbytes if packed else 0)
                        self.assertEqual(receipt.host_to_device_bytes, 0)
                        self.assertEqual(receipt.budget.borrowed_device_backing_peak_bytes, source.source.nbytes)
                        self.assertEqual(receipt.budget.backend_device_peak_bytes, expected.nbytes if packed else 0)
                        self.assertEqual(receipt.budget.backend_device_capacity_bytes, expected.nbytes if packed else 0)
                        if packed:
                            self.assertGreater(receipt.budget.backend_resource_control_peak_bytes, 0)
                            self.assertGreaterEqual(receipt.budget.admission_peak_bytes,
                                                    receipt.budget.backend_resource_control_peak_bytes)
                        _assert_gdal_samples(self, path, expected)
                    finally:
                        source.close()
            self.assertFalse(any(p.name.startswith(".cugeo-raster-") for p in root.iterdir()))

    def test_strided_single_band_hw_and_chw(self):
        pixels = (np.arange(11)[:, None] * 100 + np.arange(19)[None, :]).astype(np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            for driver, chw, layout in itertools.product(
                ("GTiff", "nvJPEG2000"), (False, True), ("bsq", "padded-bsq", "stepped")
            ):
                with self.subTest(driver=driver, chw=chw, layout=layout):
                    source = _CudaStridedArray(self.cuda, pixels[None], layout)
                    if not chw:
                        source.view_shape = source.view_shape[1:]
                        source.view_strides = source.view_strides[1:]
                    try:
                        path = pathlib.Path(directory) / ("single.tif" if driver == "GTiff" else "single.jp2")
                        profile = cugeo.raster.RasterWriteProfile(
                            driver=driver, width=19, height=11, count=1, dtype="uint16")
                        with cugeo.raster.open(path, "w", profile=profile) as writer:
                            writer.write(source, indexes=None if chw else 1, stream=self.cuda)
                        _assert_gdal_samples(self, path, pixels[None])
                    finally:
                        source.close()

    def test_strided_encoder_sample_types_preserve_bits(self):
        """On demand: raster-writing.md preserves native sample bits through packing/descriptors."""
        cases = (("GTiff", dtype, count) for dtype, count in itertools.product(
            ("uint8", "uint16", "float32"), (1, 3, 4, 5)))
        cases = (*cases, ("nvJPEG2000", "uint8", 1), ("nvJPEG2000", "uint8", 3))
        with tempfile.TemporaryDirectory() as directory:
            for driver, dtype, count in cases:
                expected = _pixels(dtype, count)
                expected = expected[None] if count == 1 else expected.transpose(2, 0, 1).copy()
                if dtype == "float32":
                    expected.flat[0] = -0.0
                    expected.flat[5] = np.uint32(0x7fc01234).view(np.float32)
                for layout in ("bil", "stepped"):
                    with self.subTest(driver=driver, dtype=dtype, count=count, layout=layout):
                        source = _CudaStridedArray(self.cuda, expected, layout)
                        try:
                            path = pathlib.Path(directory) / ("types.tif" if driver == "GTiff" else "types.jp2")
                            profile = _profile(driver, dtype, count,
                                               "none" if driver == "GTiff" else "jpeg2000-lossless",
                                               "strips", "auto")
                            with cugeo.raster.open(path, "w", profile=profile) as writer:
                                writer.write(source, stream=self.cuda)
                            _assert_gdal_samples(self, path, expected)
                        finally:
                            source.close()

    def test_strided_pending_producers_reuse_and_abort(self):
        """On demand: synchronous mutation drains source dependencies and abort removes output."""
        expected = _pixels("uint16", 3).transpose(2, 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for driver, layout in itertools.product(
                ("GTiff", "nvJPEG2000"), ("bsq", "bil", "stepped")
            ):
                profile = _profile(driver, "uint16", 3,
                                   "none" if driver == "GTiff" else "jpeg2000-lossless",
                                   "strips", "auto")
                path = root / ("ordered.tif" if driver == "GTiff" else "ordered.jp2")
                for held in (False, True):
                    with self.subTest(driver=driver, layout=layout, held=held):
                        source = _CudaStridedArray(self.cuda, expected, layout, held=held)
                        try:
                            if held:
                                observation = _write_held_source(path, source, profile, self.cuda)
                                self.assertTrue(observation["entered"])
                                self.assertTrue(observation["pending_at_release"])
                                self.assertFalse(observation["returned_while_held"])
                            else:
                                with cugeo.raster.open(path, "w", profile=profile) as writer:
                                    writer.write(source, stream=self.cuda)
                            _assert_gdal_samples(self, path, expected)
                        finally:
                            source.close()
                source = _CudaStridedArray(self.cuda, expected, layout)
                before = path.read_bytes()
                writer = cugeo.raster.open(path, "w", profile=profile)
                try:
                    writer.write(source, stream=self.cuda)
                    source.close()
                    writer.abort()
                    self.assertEqual(path.read_bytes(), before)
                    self.assertTrue(writer.closed)
                finally:
                    source.close()
                    writer.abort()
            self.assertFalse(any(p.name.startswith(".cugeo-raster-") for p in root.iterdir()))

    def test_contiguous_cupy_chw_source_can_be_reused_before_close(self):
        import cupy as cp
        expected = _pixels("uint16", 3).transpose(2, 0, 1).copy()
        with tempfile.TemporaryDirectory() as directory, cp.cuda.Stream(non_blocking=True) as stream:
            for driver in ("GTiff", "nvJPEG2000"):
                with self.subTest(driver=driver):
                    source = cp.asarray(expected)
                    self.assertTrue(source.flags.c_contiguous)
                    path = pathlib.Path(directory) / ("cupy.tif" if driver == "GTiff" else "cupy.jp2")
                    profile = _profile(driver, "uint16", 3,
                                       "none" if driver == "GTiff" else "jpeg2000-lossless",
                                       "strips", "auto")
                    with cugeo.raster.open(path, "w", profile=profile) as writer:
                        writer.write(source, stream=stream)
                        source.fill(0)
                        del source
                    _assert_gdal_samples(self, path, expected)

    def test_strided_allocation_and_encoder_failure_cleanup(self):
        """On demand: real allocator exhaustion is retryable; submitted codec failure drains."""
        boundary = os.environ.get("CUGEO_WRITER_LAYOUT_FAILURE_LIBRARY")
        if boundary is None:
            required = ("CUDA_HOME", "NVTIFF_ROOT", "NVJPEG2K_ROOT")
            if any(name not in os.environ for name in required):
                self.skipTest("CUDA_HOME, NVTIFF_ROOT and NVJPEG2K_ROOT are required for failure injection")
            with tempfile.TemporaryDirectory() as directory:
                boundary = str(pathlib.Path(directory) / "writer-failures.so")
                root = pathlib.Path(__file__).resolve().parents[1]
                command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                           "-shared", "-fPIC", *(f"-I{os.environ[name]}/include" for name in required),
                           str(root / "tests/writer_layout_failures.cpp"), "-ldl",
                           f"-L{os.environ['CUDA_HOME']}/lib64", "-lcudart",
                           f"-L{os.environ['NVTIFF_ROOT']}/lib",
                           f"-L{os.environ['NVJPEG2K_ROOT']}/lib", "-Wl,--no-as-needed",
                           "-l:libnvtiff.so.0", "-l:libnvjpeg2k.so.0", "-o", boundary]
                subprocess.run(command, check=True)
                environment = dict(os.environ, CUGEO_WRITER_LAYOUT_FAILURE_LIBRARY=boundary,
                                   LD_PRELOAD=boundary)
                completed = subprocess.run(
                    ["uv", "run", "--project", str(root), "--no-sync", "python", "-m", "unittest", self.id(), "-v"],
                    env=environment, text=True, capture_output=True)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            return
        controls = ct.CDLL(boundary)
        controls.cugeo_test_writer_layout_failure.argtypes = [ct.c_uint, ct.c_size_t]
        controls.cugeo_test_writer_layout_result.restype = ct.c_uint
        pixels = _pixels("uint16", 3).transpose(2, 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for driver, mode in itertools.product(("GTiff", "nvJPEG2000"), (1, 2)):
                with self.subTest(driver=driver, mode=mode):
                    source = _CudaStridedArray(self.cuda, pixels, "stepped")
                    path = root / ("failure.tif" if driver == "GTiff" else "failure.jp2")
                    path.write_bytes(b"preserve destination")
                    writer = cugeo.raster.open(
                        path, "w", driver=driver, width=47, height=35, count=3, dtype="uint16")
                    try:
                        controls.cugeo_test_writer_layout_failure(mode, self.cuda.ptr)
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as failure:
                            writer.write(source, stream=self.cuda)
                        self.assertEqual(failure.exception.code, 8 if mode == 1 else 4)
                        self.assertNotEqual(controls.cugeo_test_writer_layout_result(), 0,
                                            "failure boundary must run and scratch must retire after completion")
                        self.assertEqual(path.read_bytes(), b"preserve destination")
                        if mode == 1:
                            self.assertFalse(writer.closed)
                            writer.write(source, stream=self.cuda)
                            writer.close()
                            _assert_gdal_samples(self, path, pixels)
                        else:
                            self.assertTrue(writer.closed)
                            with self.assertRaises(cugeo.raster.CugeoRasterError) as terminal:
                                writer.close()
                            self.assertEqual(terminal.exception.code, 4)
                            self.assertEqual(path.read_bytes(), b"preserve destination")
                    finally:
                        source.close()
                        writer.abort()
            self.assertFalse(any(p.name.startswith(".cugeo-raster-") for p in root.iterdir()))

    def test_strided_packing_control_budget_refusal_is_retryable(self):
        """On demand: writer admission refuses controls before source reads or staged mutation."""
        library = _typed_library()
        pixels = np.arange(24 * 32, dtype=np.uint16).astype(np.uint8).reshape(1, 24, 32)
        with tempfile.TemporaryDirectory() as directory:
            for driver in ("GTiff", "nvJPEG2000"):
                with self.subTest(driver=driver), cugeo.raster.cuda.MemoryAdmission(16 * 1024, 1024) as admission:
                    path = pathlib.Path(directory) / ("budget.tif" if driver == "GTiff" else "budget.jp2")
                    path.write_bytes(b"old destination")
                    values, owners = _marshal_creation(_creation_items(None, dict(
                        driver=driver, width=32, height=24, count=1, dtype="uint8")))
                    options = _WriterSessionOptions()
                    options.abi_size = ct.sizeof(options)
                    options.admission = admission._handle.value
                    options.staging_buffer_bytes = 8
                    handle, error = ct.c_void_p(), error_record()
                    self.assertEqual(library.cugeo_raster_writer_session_create(
                        os.fsencode(path), None, values, len(values), ct.byref(options),
                        ct.byref(handle), ct.byref(error)), 0, bytes(error.message))
                    source = _CudaStridedArray(self.cuda, pixels, "stepped")
                    direct = _CudaStridedArray(self.cuda, pixels, "bip")
                    try:
                        baseline = admission.info().current_bytes
                        native, _ = _native_device_write_source(source)
                        self.assertEqual(library.cugeo_raster_writer_session_write(
                            handle, ct.byref(native), source.source.nbytes, self.cuda.ptr, ct.byref(error)),
                            8, bytes(error.message))
                        self.assertEqual(admission.info().current_bytes, baseline)
                        self.assertEqual(path.read_bytes(), b"old destination")
                        native, _ = _native_device_write_source(direct)
                        self.assertEqual(library.cugeo_raster_writer_session_write(
                            handle, ct.byref(native), direct.source.nbytes, self.cuda.ptr, ct.byref(error)),
                            0, bytes(error.message))
                        self.assertEqual(library.cugeo_raster_writer_session_close(handle, ct.byref(error)),
                                         0, bytes(error.message))
                        _assert_gdal_samples(self, path, pixels)
                    finally:
                        source.close()
                        direct.close()
                        library.cugeo_raster_writer_session_release(handle)
                    self.assertEqual(admission.info().current_bytes, 0)
                    _ = owners

    def test_jp2_alias_refuses_an_otherwise_supported_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "output.jp2"
            creation = dict(driver="nvJPEG2000", width=47, height=35, count=1, dtype="uint16")
            writer = cugeo.raster.open(path, "w", **creation)
            writer.abort()
            with self.assertRaises(cugeo.raster.UnsupportedError) as failure:
                cugeo.raster.open(path, "w", **dict(creation, driver="JP2"))
            self.assertEqual(failure.exception.code, 2)
            self.assertFalse(path.exists())

    def test_public_generic_cai_and_queried_allocation_facts(self) -> None:
        library = _typed_library()
        pixels = _pixels("uint16", 1)
        source = _CudaArray(self.cuda, pixels)
        self.addCleanup(source.close)
        base, capacity, device, available = ct.c_uint64(), ct.c_uint64(), ct.c_int32(), ct.c_uint64()
        error = error_record()
        query = library.cugeo_raster_writer_device_facts
        self.assertEqual(query(source.ptr + 2, ct.byref(base), ct.byref(capacity),
                               ct.byref(device), ct.byref(available), ct.byref(error)), 0)
        self.assertEqual(base.value, source.ptr)
        self.assertEqual(capacity.value, pixels.nbytes)
        self.assertEqual(device.value, 0)
        self.assertGreater(available.value, 0)
        self.assertEqual(query(pixels.ctypes.data, ct.byref(base), ct.byref(capacity),
                               ct.byref(device), ct.byref(available), ct.byref(error)), 1)
        self.assertEqual((base.value, capacity.value, device.value, available.value), (0, 0, -1, 0))
        driver = self.cuda.driver
        driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        previous, foreign = ct.c_void_p(), ct.c_void_p()
        self.cuda._check(driver.cuCtxGetCurrent(ct.byref(previous)), "cuCtxGetCurrent")
        self.cuda._check(driver.cuCtxCreate_v2(ct.byref(foreign), 0, 0), "cuCtxCreate")
        try:
            self.assertEqual(query(source.ptr, ct.byref(base), ct.byref(capacity),
                                   ct.byref(device), ct.byref(available), ct.byref(error)), 1)
            self.assertEqual((base.value, capacity.value, device.value, available.value), (0, 0, -1, 0))
        finally:
            self.cuda._check(driver.cuCtxSetCurrent(previous), "cuCtxSetCurrent")
            self.cuda._check(driver.cuCtxDestroy_v2(foreign), "cuCtxDestroy")
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            short_path = root / "mismatch.tif"
            short = cugeo.raster.open(short_path, "w", driver="GTiff", width=pixels.shape[1],
                                      height=pixels.shape[0] - 1, count=1, dtype="uint16")
            self.addCleanup(short.abort)
            native, _ = _native_device_write_source(source)
            native.height -= 1
            native.extent_bytes -= native.row_stride_bytes
            self.assertEqual(library.cugeo_raster_writer_session_write(
                short._handle, ct.byref(native), native.extent_bytes, self.cuda.ptr, ct.byref(error)), 1)
            self.assertFalse(short.closed)
            self.assertFalse(short_path.exists())
            short.abort()
            path = root / "generic.tif"
            writer = cugeo.raster.open(path, "w", driver="GTiff", width=pixels.shape[1],
                                       height=pixels.shape[0], count=1, dtype="uint16")
            self.addCleanup(writer.abort)
            writer.write(source, indexes=1, stream=self.cuda)
            self.assertEqual(writer.budget.borrowed_device_backing_peak_bytes, pixels.nbytes)
            source.close()
            self.assertFalse(path.exists())
            writer.close()
            self.assertEqual(_external_pixels(path, root), pixels.tobytes())

    def test_public_cupy_backing_view_uses_the_native_allocation(self) -> None:
        import cupy as cp
        pixels = _pixels("uint16", 1)
        with cp.cuda.Stream(non_blocking=True) as stream:
            allocation = cp.empty((pixels.shape[0] + 1, pixels.shape[1]), cp.uint16)
            source = allocation[:pixels.shape[0]]
            source.set(pixels, stream=stream)
            with tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                path = root / "cupy.tif"
                writer = cugeo.raster.open(path, "w", driver="GTiff", width=pixels.shape[1],
                                           height=pixels.shape[0], count=1, dtype="uint16")
                self.addCleanup(writer.abort)
                writer.write(source, indexes=1, stream=stream)
                self.assertGreaterEqual(writer.budget.borrowed_device_backing_peak_bytes, allocation.data.mem.size)
                del allocation, source
                writer.close()
                self.assertEqual(_external_pixels(path, root), pixels.tobytes())

    def test_native_session_device_completion_close_and_abort(self) -> None:
        """On-demand: explicit known cudaMalloc backing, completed mutation, sole close publication."""
        library = _typed_library()
        cases = (
            ("GTiff", "uint16", 3, "lzw", "tiles", "no"),
            ("GTiff", "float32", 4, "none", "strips", "yes"),
            ("nvJPEG2000", "uint16", 3, "jpeg2000-lossless", "strips", "auto"),
        )
        def check(status, error):
            self.assertEqual(status, 0, f"native status {status}: {bytes(error.message)!r}")
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for held in (False, True):
                for index, (driver, dtype, count, compression, layout, variant) in enumerate(cases):
                    with self.subTest(driver=driver, dtype=dtype, held=held):
                        pixels = _pixels(dtype, count)
                        profile = _profile(driver, dtype, count, compression, layout, variant)
                        path = root / f"native-{held}-{index}.{'jp2' if index == 2 else 'tif'}"
                        path.write_bytes(b"old-destination")
                        values, owners = _marshal_creation(_creation_items(profile, {}))
                        options = _WriterSessionOptions()
                        options.abi_size = ct.sizeof(options)
                        handle = ct.c_void_p()
                        error = error_record()
                        check(library.cugeo_raster_writer_session_create(
                            os.fsencode(path), None, values, len(values), ct.byref(options),
                            ct.byref(handle), ct.byref(error)), error)
                        source = None
                        try:
                            receipt = _RasterWriteReceiptV1()
                            receipt.abi_size = ct.sizeof(receipt)
                            present = ct.c_uint32(1)
                            check(library.cugeo_raster_writer_session_get_receipt(
                                handle, ct.byref(receipt), ct.byref(present), ct.byref(error)), error)
                            self.assertEqual(present.value, 0)
                            self.assertEqual(path.read_bytes(), b"old-destination")
                            source = _CudaArray(self.cuda, pixels, held=held)
                            native, interface = _native_device_write_source(source)
                            returned = threading.Event()
                            observation = {}
                            def release():
                                returned.wait(_RELEASE_BOUND_SECONDS)
                                observation['returned_while_held'] = returned.is_set()
                                observation['pending_at_release'] = source.pending()
                                source.release()
                            thread = threading.Thread(target=release) if held else None
                            if thread is not None:
                                thread.start()
                            try:
                                status = library.cugeo_raster_writer_session_write(
                                    handle, ct.byref(native), pixels.nbytes, self.cuda.ptr, ct.byref(error))
                            finally:
                                returned.set()
                                if thread is not None:
                                    thread.join()
                            check(status, error)
                            if held:
                                self.assertTrue(observation['pending_at_release'])
                                self.assertFalse(observation['returned_while_held'])
                            self.assertEqual(path.read_bytes(), b"old-destination")
                            self.assertFalse(source.pending())
                            host = pixels if pixels.ndim == 2 else pixels.transpose(2, 0, 1)
                            host_native = _native_write_source(host)
                            self.assertEqual(library.cugeo_raster_writer_session_write(
                                handle, ct.byref(host_native), pixels.nbytes, 0, ct.byref(error)), 2)
                            self.assertEqual(library.cugeo_raster_writer_session_write(
                                handle, ct.byref(native), pixels.nbytes, self.cuda.ptr, ct.byref(error)), 2)
                            source.close()
                            source = None
                            check(library.cugeo_raster_writer_session_close(handle, ct.byref(error)), error)
                            check(library.cugeo_raster_writer_session_get_receipt(
                                handle, ct.byref(receipt), ct.byref(present), ct.byref(error)), error)
                            self.assertEqual(present.value, 1)
                            self.assertEqual(receipt.backend, 3 if index == 2 else 2)
                            self.assertEqual(receipt.host_to_device_bytes, 0)
                            self.assertEqual(receipt.budget.sample_disk_bytes, 0)
                            self.assertEqual(receipt.budget.sample_allocated_bytes, 0)
                            self.assertGreater(receipt.device_to_host_bytes, 0)
                            self.assertTrue(receipt.reopened)
                            self.assertTrue(receipt.atomically_published)
                            self.assertGreater(receipt.verification_ns, 0)
                            self.assertEqual(receipt.budget.borrowed_device_backing_peak_bytes, pixels.nbytes)
                            first = path.read_bytes()
                            check(library.cugeo_raster_writer_session_close(handle, ct.byref(error)), error)
                            check(library.cugeo_raster_writer_session_abort(handle, ct.byref(error)), error)
                            self.assertEqual(path.read_bytes(), first)
                            expected = root / f"expected-{held}-{index}.npy"
                            np.save(expected, pixels)
                            script = """
import sys, numpy as np
from osgeo import gdal
assert gdal.__version__ == '3.8.4', gdal.__version__
dataset = gdal.Open(sys.argv[1])
assert dataset is not None
expected = np.load(sys.argv[2])
actual = dataset.ReadAsArray()
if expected.ndim == 3: expected = expected.transpose(2, 0, 1)
np.testing.assert_array_equal(actual, expected)
assert dataset.GetGeoTransform() == (590590., 10., 0., 5790520., 0., -10.)
assert '32631' in dataset.GetProjection()
if sys.argv[3] == 'GTiff':
    for index in range(dataset.RasterCount):
        band = dataset.GetRasterBand(index+1)
        assert band.GetScale() == .25+index
        assert band.GetOffset() == -2.5+index
print('GDAL', gdal.__version__, 'samples', actual.size)
"""
                            reference = os.environ.get('CUGEO_GDAL_REFERENCE_PYTHON', sys.executable)
                            completed = subprocess.run(
                                ['uv', 'run', '--offline', '--no-project', '--python', reference,
                                 'python', '-c', script, str(path), str(expected), driver],
                                text=True, capture_output=True)
                            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                            with cugeo.raster.open(path) as reopened:
                                bands = reopened.metadata.images[0].band_info
                                self.assertEqual(tuple(band.scale for band in bands), profile.scales)
                                self.assertEqual(tuple(band.offset for band in bands), profile.offsets)
                                self.assertEqual(reopened.nodata, profile.nodata)
                            print(completed.stdout.strip(), 'backend', receipt.backend,
                                  'D2H', receipt.device_to_host_bytes,
                                  'peak', receipt.budget.admission_peak_bytes)
                        finally:
                            if source is not None:
                                source.close()
                            library.cugeo_raster_writer_session_release(handle)
                        _ = owners, interface
            for driver, dtype, count, compression, layout, variant in cases:
                path = root / f"aborted-{driver}"
                values, owners = _marshal_creation(_creation_items(
                    _profile(driver, dtype, count, compression, layout, variant), {}))
                options = _WriterSessionOptions()
                options.abi_size = ct.sizeof(options)
                handle = ct.c_void_p()
                error = error_record()
                check(library.cugeo_raster_writer_session_create(
                    os.fsencode(path), None, values, len(values), ct.byref(options),
                    ct.byref(handle), ct.byref(error)), error)
                source = _CudaArray(self.cuda, _pixels(dtype, count))
                try:
                    native, interface = _native_device_write_source(source)
                    check(library.cugeo_raster_writer_session_write(
                        handle, ct.byref(native), source.source.nbytes, self.cuda.ptr, ct.byref(error)), error)
                    check(library.cugeo_raster_writer_session_abort(handle, ct.byref(error)), error)
                    self.assertEqual(library.cugeo_raster_writer_session_close(handle, ct.byref(error)), 1)
                    self.assertFalse(path.exists())
                finally:
                    source.close()
                    library.cugeo_raster_writer_session_release(handle)
                _ = owners, interface
            driver, dtype, count, compression, layout, variant = cases[0]
            path = root / "host-then-device.tif"
            values, owners = _marshal_creation(_creation_items(
                _profile(driver, dtype, count, compression, layout, variant), {}))
            options = _WriterSessionOptions()
            options.abi_size = ct.sizeof(options)
            handle = ct.c_void_p()
            error = error_record()
            check(library.cugeo_raster_writer_session_create(
                os.fsencode(path), None, values, len(values), ct.byref(options),
                ct.byref(handle), ct.byref(error)), error)
            pixels = _pixels(dtype, count)
            source = _CudaArray(self.cuda, pixels + 1)
            try:
                host_native = _native_write_source(pixels.transpose(2, 0, 1))
                check(library.cugeo_raster_writer_session_write(
                    handle, ct.byref(host_native), pixels.nbytes, 0, ct.byref(error)), error)
                native, interface = _native_device_write_source(source)
                self.assertEqual(library.cugeo_raster_writer_session_write(
                    handle, ct.byref(native), pixels.nbytes, self.cuda.ptr, ct.byref(error)), 2)
                check(library.cugeo_raster_writer_session_close(handle, ct.byref(error)), error)
                self.assertEqual(_external_pixels(path, root), pixels.tobytes())
            finally:
                source.close()
                library.cugeo_raster_writer_session_release(handle)
            _ = owners, interface
            self.assertFalse(any(item.name.startswith('.cugeo-raster-') for item in root.iterdir()))

    def test_host_jp2_session_packing_and_no_pixel_close(self) -> None:
        """On-demand: ordinary host staging uses the retained H2D codec and one close publisher."""
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for dtype, count in (("uint8", 1), ("uint8", 3), ("uint16", 1), ("uint16", 3)):
                for mutated in (False, True):
                    with self.subTest(dtype=dtype, count=count, mutated=mutated):
                        path = root / f"host-{dtype}-{count}-{mutated}.jp2"
                        profile = dict(driver="nvJPEG2000", width=47, height=35,
                                       dtype=dtype, count=count, nodata=7.5)
                        writer = cugeo.raster.open(path, "w", **profile)
                        try:
                            if mutated:
                                backing = np.arange(count * 37 * 51, dtype=np.uint16).astype(dtype).reshape(count, 37, 51)
                                source = backing[:, 1:36, 2:49]
                                expected = source.copy()
                                self.assertIsNone(writer.write(source))
                                backing.fill(0)
                                del source, backing
                            else:
                                expected = np.full((count, 35, 47), 8, dtype=dtype)
                            self.assertFalse(path.exists())
                            self.assertIsNone(writer.receipt)
                            writer.close()
                            receipt = writer.receipt
                            self.assertEqual(receipt.backend, "nvjpeg2000")
                            self.assertEqual(receipt.host_to_device_bytes, expected.nbytes)
                            # The writer contract reports managed device capacity separately from host admission.
                            self.assertEqual(receipt.budget.backend_device_capacity_bytes, expected.nbytes)
                            self.assertEqual(receipt.budget.backend_device_peak_bytes, expected.nbytes)
                            self.assertGreater(receipt.budget.backend_resource_control_peak_bytes, 0)
                            self.assertGreaterEqual(receipt.budget.admission_peak_bytes,
                                                    receipt.budget.backend_resource_control_peak_bytes)
                            self.assertGreater(receipt.device_to_host_bytes, 0)
                            self.assertTrue(receipt.reopened and receipt.atomically_published)
                            if mutated:
                                self.assertEqual(receipt.budget.borrowed_host_backing_peak_bytes,
                                                 count * 37 * 51 * np.dtype(dtype).itemsize)
                            reference_path = root / f"host-{dtype}-{count}-{mutated}.npy"
                            np.save(reference_path, expected if count > 1 else expected[0])
                            script = """
import sys, numpy as np
from osgeo import gdal
gdal.UseExceptions()
assert gdal.__version__ == '3.8.4'
dataset = gdal.Open(sys.argv[1])
np.testing.assert_array_equal(dataset.ReadAsArray(), np.load(sys.argv[2]))
assert dataset.GetSpatialRef() is None
assert dataset.GetGeoTransform(can_return_null=True) is None
print('GDAL 3.8.4 host JP2 samples', np.load(sys.argv[2]).size)
"""
                            reference = os.environ.get('CUGEO_GDAL_REFERENCE_PYTHON', sys.executable)
                            completed = subprocess.run(
                                ['uv', 'run', '--offline', '--no-project', '--python', reference,
                                 'python', '-c', script, str(path), str(reference_path)],
                                text=True, capture_output=True)
                            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                            print(completed.stdout.strip(), 'H2D', receipt.host_to_device_bytes,
                                  'D2H', receipt.device_to_host_bytes)
                        finally:
                            writer.abort()

    def test_host_jp2_control_budget_failure_preserves_target_and_terminal_error(self) -> None:
        """On-demand: native resource controls join admission before close publishes."""
        library = _typed_library()
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            path = root / "budget.jp2"
            path.write_bytes(b"old destination")
            profile = dict(driver="nvJPEG2000", width=32, height=24, count=1, dtype="uint8")
            values, owners = _marshal_creation(_creation_items(None, profile))
            with cugeo.raster.cuda.MemoryAdmission(16 * 1024, 1024) as admission:
                options = _WriterSessionOptions()
                options.abi_size = ct.sizeof(options)
                options.admission = admission._handle.value
                options.staging_buffer_bytes = 8
                handle = ct.c_void_p()
                error = error_record()
                self.assertEqual(library.cugeo_raster_writer_session_create(
                    os.fsencode(path), None, values, len(values), ct.byref(options),
                    ct.byref(handle), ct.byref(error)), 0, bytes(error.message))
                try:
                    would_block = admission.info().would_block
                    self.assertEqual(library.cugeo_raster_writer_session_close(handle, ct.byref(error)), ErrorCode.RESOURCE_LIMIT)
                    self.assertGreater(admission.info().would_block, would_block)
                    failure = (error.code, bytes(error.message))
                    self.assertEqual(error.code, ErrorCode.RESOURCE_LIMIT)
                    self.assertEqual(library.cugeo_raster_writer_session_close(handle, ct.byref(error)), ErrorCode.RESOURCE_LIMIT)
                    self.assertEqual((error.code, bytes(error.message)), failure)
                    self.assertEqual(path.read_bytes(), b"old destination")
                    self.assertEqual(list(root.iterdir()), [path])
                finally:
                    library.cugeo_raster_writer_session_release(handle)
                self.assertEqual(admission.info().current_bytes, 0)

    def test_one_pixel_jp2_extents_are_unsupported(self) -> None:
        """On-demand: raster-writing.md's JP2 extent refusal for host and device input."""
        try:
            from PIL import Image, features
        except ImportError:
            self.skipTest("Pillow with OpenJPEG is required for the independent writer oracle")
        if not features.check_codec("jpg_2000"):
            self.skipTest("Pillow with OpenJPEG is required for the independent writer oracle")
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for height, width in ((1, 1), (9, 1), (1, 9)):
                pixels = np.arange(height * width, dtype=np.uint16).reshape(height, width) * 37
                reference = root / f"reference-{height}-{width}.jp2"
                Image.fromarray(pixels).save(reference, num_resolutions=1, irreversible=False)
                with Image.open(reference) as decoded:
                    np.testing.assert_array_equal(np.asarray(decoded), pixels)
                profile = dataclasses.replace(
                    _profile("nvJPEG2000", "uint16", 1, "jpeg2000-lossless", "strips", "auto"),
                    width=width, height=height,
                )
                for device in (False, True):
                    with self.subTest(height=height, width=width, device=device):
                        path = root / f"refused-{height}-{width}-{device}.jp2"
                        path.write_bytes(b"keep-me")
                        source = _CudaArray(self.cuda, pixels) if device else pixels
                        try:
                            creation, owners = _marshal_creation(_creation_items(profile, {}))
                            library = _typed_library()
                            session = ct.c_void_p(1)
                            options = _WriterSessionOptions()
                            options.abi_size = ct.sizeof(options)
                            error = error_record()
                            status = library.cugeo_raster_writer_session_create(
                                os.fsencode(path), None, creation, len(creation), ct.byref(options),
                                ct.byref(session), ct.byref(error),
                            )
                            try:
                                self.assertEqual(status, 2)
                                self.assertEqual(error.code, 2)
                                self.assertIsNone(session.value)
                            finally:
                                if session.value:
                                    library.cugeo_raster_writer_session_release(session)
                            _ = owners
                            with self.assertRaises(cugeo.raster.UnsupportedError) as raised:
                                with cugeo.raster.open(path, "w", profile=profile) as writer:
                                    writer.write(source, indexes=1, stream=self.cuda if device else None)
                            self.assertEqual(raised.exception.code, 2)
                            self.assertEqual(path.read_bytes(), b"keep-me")
                        finally:
                            if device:
                                source.close()

    def test_small_non_power_of_two_jp2_writes_match_openjpeg(self) -> None:
        try:
            from PIL import Image, features
        except ImportError:
            self.skipTest("Pillow with OpenJPEG is required for the independent writer oracle")
        if not features.check_codec("jpg_2000"):
            self.skipTest("Pillow with OpenJPEG is required for the independent writer oracle")
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for height, width in ((2, 2), (2, 9), (9, 2), (6, 6), (12, 12), (17, 31)):
                pixels = np.arange(height * width, dtype=np.uint16).reshape(height, width) * 37
                profile = dataclasses.replace(
                    _profile("nvJPEG2000", "uint16", 1, "jpeg2000-lossless", "strips", "auto"),
                    width=width, height=height,
                )
                for device in (False, True):
                    with self.subTest(height=height, width=width, device=device):
                        path = root / f"small-{height}-{width}-{device}.jp2"
                        source = _CudaArray(self.cuda, pixels) if device else pixels
                        try:
                            with cugeo.raster.open(path, "w", profile=profile) as writer:
                                writer.write(source, indexes=1, stream=self.cuda if device else None)
                        finally:
                            if device:
                                source.close()
                        with Image.open(path) as decoded:
                            np.testing.assert_array_equal(np.asarray(decoded), pixels)
                        with cugeo.raster.open(path) as reopened:
                            self.assertEqual(reopened.transform, profile.transform)
                            self.assertEqual(reopened.crs.to_epsg(), profile.crs.to_epsg())
                            self.assertEqual(reopened.nodata, profile.nodata)
                            bands = reopened.metadata.images[0].band_info
                            self.assertEqual(
                                tuple(band.color_interpretation for band in bands),
                                profile.colorinterp,
                            )
                            self.assertEqual(tuple(band.scale for band in bands), profile.scales)
                            self.assertEqual(tuple(band.offset for band in bands), profile.offsets)

    def test_nvtiff_supported_matrix_preserves_pixels_and_metadata(self) -> None:
        cases = tuple(
            itertools.product(
                ("uint8", "uint16", "float32"),
                (1, 3, 4, 5),
                ("none", "lzw", "deflate"),
                ("strips", "tiles"),
                ("no", "yes"),
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for index, (dtype, count, compression, layout, bigtiff) in enumerate(cases):
                with self.subTest(
                    dtype=dtype,
                    count=count,
                    compression=compression,
                    layout=layout,
                    bigtiff=bigtiff,
                ):
                    pixels = _pixels(dtype, count)
                    source = _CudaArray(self.cuda, pixels)
                    self.addCleanup(source.close)
                    profile = _profile(
                        "GTiff",
                        dtype,
                        count,
                        compression,
                        layout,
                        bigtiff,
                        rpc=index == 42,
                    )
                    path = root / f"nvtiff-{index}.tif"
                    with cugeo.raster.open(path, "w", profile=profile) as writer:
                        writer.write(source, indexes=1 if count == 1 else None, stream=self.cuda)
                    receipt = writer.receipt
                    self.assertEqual(receipt.backend, "nvtiff")
                    self.assertEqual(receipt.compression, compression)
                    self.assertEqual(receipt.host_to_device_bytes, 0)
                    self.assertGreater(receipt.device_to_host_bytes, 0)
                    self.assertEqual(receipt.layout_conversion_bytes, 0)
                    self.assertEqual(receipt.peak_host_staging_bytes, 0)
                    self.assertGreater(receipt.codec_setup_ns, 0)
                    self.assertGreater(receipt.codec_encode_ns, 0)
                    self.assertGreater(receipt.codec_finalize_ns, 0)
                    self.assertGreater(receipt.encoded_write_ns, 0)
                    self.assertGreater(receipt.codec_cleanup_ns, 0)
                    self.assertGreater(receipt.staging_parse_ns, 0)
                    self.assertGreater(receipt.container_assembly_ns, 0)
                    self.assertGreater(receipt.file_sync_ns, 0)
                    self.assertGreater(receipt.verification_ns, 0)
                    self.assertGreater(receipt.publication_ns, 0)
                    self.assertTrue(receipt.reopened)
                    self.assertTrue(receipt.atomically_published)
                    self.assertEqual(_external_pixels(path, root), pixels.tobytes())
                    with cugeo.raster.open(path) as reopened:
                        actual = (
                            reopened.read(1, out=np.empty_like(pixels))
                            if count == 1
                            else reopened.read(out=np.empty_like(pixels).transpose(2, 0, 1))
                        )
                        self.assertTrue(
                            np.array_equal(actual, pixels if count == 1 else pixels.transpose(2, 0, 1), equal_nan=True)
                        )
                    info = _gdal_info(path)
                    structure = info.get("metadata", {}).get("IMAGE_STRUCTURE", {})
                    if compression != "none":
                        self.assertEqual(structure["COMPRESSION"], compression.upper())
                        self.assertEqual(structure["PREDICTOR"], "2")
                    self.assertEqual(info["size"], [47, 35])
                    self.assertEqual(info["geoTransform"], [590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0])
                    self.assertIn("32631", info["coordinateSystem"]["wkt"])
                    bands = info["bands"]
                    self.assertEqual(
                        [band["colorInterpretation"].lower() for band in bands],
                        list(_colors(count)),
                    )
                    self.assertEqual(
                        [band.get("scale") for band in bands],
                        list(profile.scales),
                    )
                    self.assertEqual(
                        [band.get("offset") for band in bands],
                        list(profile.offsets),
                    )
                    if index == 42:
                        self.assertIn("RPC", info["metadata"])

    def test_device_write_reads_source_after_pending_work_on_its_stream(self) -> None:
        """A device write orders its source reads after the producer's work on the stream the
        source's CUDA Array Interface names, and returns a complete file."""
        cases = (
            ("GTiff", "float32", 4, "none", "tiles", "yes"),
            ("GTiff", "float32", 5, "none", "strips", "no"),
            ("GTiff", "uint16", 3, "lzw", "tiles", "no"),
            ("GTiff", "uint16", 3, "deflate", "tiles", "no"),
            ("nvJPEG2000", "uint16", 3, "jpeg2000-lossless", "strips", "auto"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for held in (False, True):
                # The first write of each codec path does one-time setup that waits for the
                # whole device, which would order even a wrong-stream read after the upload,
                # so the held writes follow an unheld write of every case.
                for index, (driver, dtype, count, compression, layout, bigtiff) in enumerate(
                    cases
                ):
                    with self.subTest(
                        held=held,
                        driver=driver,
                        dtype=dtype,
                        count=count,
                        compression=compression,
                        layout=layout,
                        bigtiff=None if driver == "nvJPEG2000" else bigtiff,
                    ):
                        pixels = _pixels(dtype, count)
                        copy = self.cuda.lib.cudaMemcpyAsync
                        copy_streams = []

                        def recorded_copy(*arguments: object) -> int:
                            copy_streams.append(arguments[4].value)
                            return copy(*arguments)

                        with mock.patch.object(self.cuda.lib, "cudaMemcpyAsync", recorded_copy):
                            source = _CudaArray(self.cuda, pixels, held=held)
                        self.addCleanup(source.close)
                        # A failure here must not leave the stream held for the next case.
                        try:
                            self.assertEqual(
                                copy_streams,
                                [self.cuda.ptr],
                                "the upload must run on the stream the source's interface names",
                            )
                            profile = _profile(driver, dtype, count, compression, layout, bigtiff)
                            suffix = "jp2" if driver == "nvJPEG2000" else "tif"
                            path = root / f"ordered-{int(held)}-{index}.{suffix}"
                            if held:
                                observed = _write_held_source(path, source, profile, self.cuda)
                                self.assertTrue(observed["entered"], "the native write must run")
                                self.assertTrue(
                                    observed["pending_at_release"],
                                    "the upload must stay pending until the native write runs",
                                )
                                # The write publishes a complete file before it returns, so a
                                # return while the upload is held read the source out of order.
                                self.assertFalse(
                                    observed["returned_while_held"],
                                    "the write returned before its source's producer ran",
                                )
                            else:
                                with cugeo.raster.open(path, "w", profile=profile) as writer:
                                    writer.write(source, stream=self.cuda)
                            self.assertEqual(_external_pixels(path, root), pixels.tobytes())
                        finally:
                            source.release()

    def test_nvjpeg2000_supported_matrix_preserves_pixels_and_owned_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for index, (dtype, count) in enumerate(
                (("uint8", 1), ("uint8", 3), ("uint16", 1), ("uint16", 3))
            ):
                with self.subTest(dtype=dtype, count=count):
                    pixels = _pixels(dtype, count)
                    source = _CudaArray(self.cuda, pixels)
                    self.addCleanup(source.close)
                    profile = _profile(
                        "nvJPEG2000",
                        dtype,
                        count,
                        "jpeg2000-lossless",
                        "strips",
                        "auto",
                        rpc=index == 3,
                    )
                    path = root / f"nvjpeg2k-{index}.jp2"
                    with cugeo.raster.open(path, "w", profile=profile) as writer:
                        writer.write(source, indexes=1 if count == 1 else None, stream=self.cuda)
                    receipt = writer.receipt
                    self.assertEqual(receipt.backend, "nvjpeg2000")
                    self.assertEqual(receipt.host_to_device_bytes, 0)
                    self.assertGreater(receipt.device_to_host_bytes, 0)
                    self.assertGreater(receipt.codec_encode_ns, 0)
                    self.assertGreater(receipt.encoded_write_ns, 0)
                    self.assertGreater(receipt.container_assembly_ns, 0)
                    self.assertGreater(receipt.file_sync_ns, 0)
                    self.assertGreater(receipt.verification_ns, 0)
                    self.assertGreater(receipt.publication_ns, 0)
                    self.assertEqual(_external_pixels(path, root), pixels.tobytes())
                    with cugeo.raster.open(path) as reopened:
                        self.assertEqual(reopened.transform, profile.transform)
                        self.assertEqual(reopened.crs.to_epsg(), 32631)
                        self.assertEqual(reopened.nodata, profile.nodata)
                        image = reopened.metadata.images[0]
                        self.assertEqual(
                            tuple(band.color_interpretation for band in image.band_info),
                            profile.colorinterp,
                        )
                        self.assertEqual(
                            tuple(band.scale for band in image.band_info), profile.scales
                        )
                        self.assertEqual(
                            tuple(band.offset for band in image.band_info), profile.offsets
                        )
                        self.assertEqual(reopened.metadata.georeference.rpcs, profile.rpcs)
                    info = _gdal_info(path)
                    self.assertIn("32631", info["coordinateSystem"]["wkt"])
                    self.assertEqual(info["geoTransform"], [590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0])

    def test_nvtiff_creation_dtype_matches_rasterio(self):
        for source, expected in geotiff_cast_cases():
            if expected.dtype.name not in {"uint8", "uint16", "float32"}:
                continue
            with self.subTest(source=source.dtype, target=expected.dtype):
                offsets = np.arange(6).reshape(3, 2, 1)
                sample_indexes = (offsets + np.arange(source.size)) % source.size
                pixels, output = source[sample_indexes], expected[sample_indexes]
                check_stream = (source.dtype.name, expected.dtype.name) == ("float64", "float32")
                device = _CudaStridedArray(self.cuda, pixels, "stepped", held=check_stream)
                try:
                    profile = cugeo.raster.RasterWriteProfile(
                        driver="GTiff", width=source.size, height=pixels.shape[1], count=3,
                        colorinterp=("red", "green", "blue"), dtype=expected.dtype.name,
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        path = pathlib.Path(directory) / "cast.tif"
                        if check_stream:
                            observed = _write_held_source(path, device, profile, self.cuda)
                            self.assertTrue(observed["entered"])
                            self.assertTrue(observed["pending_at_release"])
                            self.assertFalse(observed["returned_while_held"])
                            _assert_gdal_samples(self, path, output)
                        with cugeo.raster.open(path, "w", profile=profile) as writer:
                            writer.write(device, stream=self.cuda)
                        receipt = writer.receipt
                        _assert_gdal_samples(self, path, output)
                        self.assertEqual(receipt.host_to_device_bytes, 0)
                        self.assertEqual(receipt.device_to_host_bytes, receipt.encoded_payload_bytes)
                        self.assertEqual(receipt.budget.backend_device_peak_bytes, output.nbytes)
                        self.assertEqual(receipt.device_to_device_bytes, output.nbytes)
                        if check_stream:
                            tight = _CudaStridedArray(self.cuda, pixels, "bip")
                            try:
                                with cugeo.raster.open(path, "w", profile=profile) as writer:
                                    writer.write(tight, stream=self.cuda)
                                receipt = writer.receipt
                                _assert_gdal_samples(self, path, output)
                                self.assertEqual(receipt.layout_conversion_bytes, 0)
                                self.assertEqual(receipt.device_to_device_bytes, output.nbytes)
                            finally:
                                tight.close()
                finally:
                    device.close()

    def test_device_rejections_leave_existing_target_unchanged(self) -> None:
        source = _CudaArray(self.cuda, _pixels("uint16", 3))
        self.addCleanup(source.close)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "existing.tif"
            sentinel = b"existing-target-must-survive"
            path.write_bytes(sentinel)
            signed_source = _CudaArray(self.cuda, _pixels("uint16", 3).astype(np.int16))
            self.addCleanup(signed_source.close)
            profile = _profile("GTiff", "uint16", 3, "deflate", "tiles", "no")
            profile = dataclasses.replace(profile, dtype="int16", nodata=-32768)
            with self.assertRaises(cugeo.raster.UnsupportedError):
                with cugeo.raster.open(path, "w", profile=profile) as writer:
                    writer.write(signed_source, stream=self.cuda)
            self.assertEqual(path.read_bytes(), sentinel)

            cog = cugeo.raster.RasterWriteProfile(
                driver="COG",
                width=47,
                height=35,
                count=3,
                dtype="uint16",
                transform=cugeo.raster.Affine(10, 0, 590590, 0, -10, 5790520),
                crs=cugeo.raster.CRS.from_epsg(32631),
                pixel_interpretation="area",
                colorinterp=("red", "green", "blue"),
                block_shape=(16, 16),
                overview_factors=(2, 4),
                overview_resampling=cugeo.raster.enums.Resampling.nearest,
            )
            with self.assertRaisesRegex(cugeo.raster.UnsupportedError, "device COG"):
                with cugeo.raster.open(path, "w", profile=cog) as writer:
                    writer.write(source, stream=self.cuda)
            self.assertEqual(path.read_bytes(), sentinel)

    def test_unsupported_cuda_pixel_dtype_preserves_writer_for_retry(self):
        pixels = _pixels("uint16", 3)
        valid = _CudaArray(self.cuda, pixels)
        self.addCleanup(valid.close)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "retry.tif"
            path.write_bytes(b"prior destination")
            profile = _profile("GTiff", "uint16", 3, "none", "strips", "no")
            with cugeo.raster.open(path, "w", profile=profile) as writer:
                for dtype in (np.bool_, np.int8):
                    with self.subTest(dtype=dtype):
                        unsupported = _CudaArray(self.cuda, pixels.astype(dtype))
                        try:
                            with self.assertRaises(cugeo.raster.UnsupportedError) as refused:
                                writer.write(unsupported, stream=self.cuda)
                            self.assertEqual(refused.exception.code, 2)
                            self.assertEqual(path.read_bytes(), b"prior destination")
                        finally:
                            unsupported.close()
                writer.write(valid, stream=self.cuda)
            _assert_gdal_samples(self, path, pixels.transpose(2, 0, 1))

    def test_device_write_rejects_cuda_array_interface_stream_zero(self) -> None:
        source = _CudaArray(self.cuda, _pixels("uint16", 3))
        self.addCleanup(source.close)

        class _StreamZero:
            __cuda_array_interface__ = {**source.__cuda_array_interface__, "stream": 0}

        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "existing.tif"
            sentinel = b"existing-target-must-survive"
            path.write_bytes(sentinel)
            profile = _profile("GTiff", "uint16", 3, "none", "tiles", "no")
            writer = cugeo.raster.DatasetWriter(path, profile=profile)
            try:
                with self.assertRaisesRegex(ValueError, "stream 0"):
                    writer.write(_StreamZero(), stream=self.cuda)
                self.assertEqual(path.read_bytes(), sentinel)
            finally:
                writer.abort()
            self.assertEqual(path.read_bytes(), sentinel)


if __name__ == "__main__":
    unittest.main()
