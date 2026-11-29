# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from affine import Affine

import ctypes as ct
import ctypes.util
from contextlib import ExitStack
import os
import sys
import unittest

import numpy as np

from python_tests.warp_nodata_oracle import cases, expected
from python_tests.sampling_policy_support import fixtures, run_case, check_boolean_layouts


class _CudaRuntime:
    def __init__(self):
        library = ctypes.util.find_library("cudart")
        if library is None:
            for candidate in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
                try:
                    self.lib = ct.CDLL(candidate)
                    break
                except OSError:
                    continue
            else:
                raise RuntimeError("CUDA Runtime is unavailable")
        else:
            self.lib = ct.CDLL(library)
        self.lib.cudaSetDevice.argtypes = [ct.c_int]
        self.lib.cudaSetDevice.restype = ct.c_int
        self.lib.cudaStreamCreateWithFlags.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_uint,
        ]
        self.lib.cudaStreamCreateWithFlags.restype = ct.c_int
        self.lib.cudaStreamDestroy.argtypes = [ct.c_void_p]
        self.lib.cudaStreamDestroy.restype = ct.c_int
        self.lib.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        self.lib.cudaMalloc.restype = ct.c_int
        self.lib.cudaFree.argtypes = [ct.c_void_p]
        self.lib.cudaFree.restype = ct.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
            ct.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ct.c_int
        self.lib.cudaMemcpy.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
        ]
        self.lib.cudaMemcpy.restype = ct.c_int
        self._check(self.lib.cudaSetDevice(0), "cudaSetDevice")
        stream = ct.c_void_p()
        self._check(
            self.lib.cudaStreamCreateWithFlags(ct.byref(stream), 1),
            "cudaStreamCreateWithFlags",
        )
        self.ptr = int(stream.value)

    @staticmethod
    def _check(code, operation):
        if code != 0:
            raise RuntimeError(f"{operation} failed with CUDA Runtime status {code}")

    def close(self):
        if self.ptr:
            self._check(
                self.lib.cudaStreamDestroy(ct.c_void_p(self.ptr)),
                "cudaStreamDestroy",
            )
            self.ptr = 0


class _CudaArray:
    def __init__(self, runtime, shape, dtype, source=None):
        self.runtime = runtime
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        pointer = ct.c_void_p()
        runtime._check(
            runtime.lib.cudaMalloc(ct.byref(pointer), self.nbytes), "cudaMalloc"
        )
        self.ptr = int(pointer.value)
        self._source = None
        if source is not None:
            self._source = np.ascontiguousarray(source, dtype=self.dtype).reshape(
                self.shape
            )
            runtime._check(
                runtime.lib.cudaMemcpyAsync(
                    ct.c_void_p(self.ptr),
                    ct.c_void_p(int(self._source.ctypes.data)),
                    self.nbytes,
                    1,
                    ct.c_void_p(runtime.ptr),
                ),
                "cudaMemcpyAsync(host-to-device)",
            )

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": ((self.shape[2], *self.shape[:2]) if len(self.shape) == 3 else self.shape),
            "typestr": self.dtype.str,
            "data": (self.ptr, False),
            "strides": ((self.dtype.itemsize, self.shape[1] * self.shape[2] * self.dtype.itemsize, self.shape[2] * self.dtype.itemsize) if len(self.shape) == 3 else None),
            "version": 3,
            "stream": self.runtime.ptr,
        }

    def get(self):
        result = np.empty(self.shape, dtype=self.dtype)
        self.runtime._check(
            self.runtime.lib.cudaMemcpy(
                ct.c_void_p(int(result.ctypes.data)),
                ct.c_void_p(self.ptr),
                self.nbytes,
                2,
            ),
            "cudaMemcpy(device-to-host)",
        )
        return result

    def close(self):
        if self.ptr:
            self.runtime._check(
                self.runtime.lib.cudaFree(ct.c_void_p(self.ptr)), "cudaFree"
            )
            self.ptr = 0


@unittest.skipUnless(
    os.environ.get("CUGEO_RASTER_RUN_CUDA_REPROJECT") == "1",
    "set CUGEO_RASTER_RUN_CUDA_REPROJECT=1 on a CUDA host",
)
class ReprojectCudaRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = _CudaRuntime()
        runtime.close()

    def test_bilinear_edges_match_gdal(self):
        import cugeo.raster as raster
        from python_tests.test_bilinear_edges import edge_cases

        stream = _CudaRuntime()
        try:
            for case in edge_cases():
                for dtype, bands, fill in ((np.float32, 1, -999), (np.uint16, 3, 0)):
                    with self.subTest(case=case["name"], dtype=dtype, bands=bands):
                        source_values = np.array(case["source"], dtype=dtype).reshape(
                            *case["source_shape"], 1).repeat(bands, axis=2)
                        shape = (*case["destination_shape"], bands)
                        oracle = np.where(np.array(case["status"]) == 0,
                                          case["values"], fill)
                        if dtype == np.uint16:
                            oracle = np.rint(oracle)
                        oracle = oracle.astype(dtype).reshape(-1, 1).repeat(bands, axis=1)
                        arrays = []
                        try:
                            source = _CudaArray(stream, source_values.shape, dtype, source_values)
                            arrays.append(source)
                            destination = _CudaArray(stream, shape, dtype)
                            arrays.append(destination)
                            status = _CudaArray(stream, tuple(case["destination_shape"]), np.uint8)
                            arrays.append(status)
                            count = status.shape[0] * status.shape[1]
                            bitmap = _CudaArray(stream, ((count + 7) // 8,), np.uint8,
                                                np.full((count + 7) // 8, 0xa5, dtype=np.uint8))
                            arrays.append(bitmap)
                            with ExitStack() as owners:
                                plan = raster.lowlevel.AffineWarp(
                                    (source_values.shape[2], *source_values.shape[:2]), (shape[2], *shape[:2]), dtype, Affine.from_gdal(*case["transform"]),
                                    resampling=raster.enums.Resampling.bilinear, output_fill=fill)
                                owners.callback(plan.close)
                                prepared = plan.prepare_cuda()
                                owners.callback(prepared.close)
                                execution = prepared.enqueue(source, destination, status,
                                                             stream=stream,
                                                             destination_validity=bitmap)
                                owners.callback(execution.close)
                                execution.wait()
                                np.testing.assert_array_equal(destination.get().reshape(-1, bands), oracle)
                                np.testing.assert_array_equal(status.get().ravel(), case["status"])
                                np.testing.assert_array_equal(
                                    np.unpackbits(bitmap.get(), bitorder="little", count=count),
                                    case["validity"])
                        finally:
                            for array in arrays:
                                array.close()
        finally:
            stream.close()

    def test_prepared_warp_any_band_nodata_values_validity_and_status(self):
        import cugeo.raster as cugeo_raster

        stream = _CudaRuntime()
        try:
            for (
                name,
                source_values,
                source_validity,
                nodata,
                interpolation,
                transform,
                shape,
            ) in cases():
                with self.subTest(name=name):
                    plan = cugeo_raster.lowlevel.AffineWarp(
                        (source_values.shape[2], *source_values.shape[:2]),
                        (source_values.shape[2], *shape),
                        source_values.dtype,
                        Affine.from_gdal(*transform),
                        resampling=cugeo_raster.enums.Resampling[interpolation],
                        source_nodata=nodata,
                        output_fill=999,
                    )
                    prepared = None
                    execution = None
                    arrays = []
                    try:
                        prepared = plan.prepare_cuda()
                        source = _CudaArray(
                            stream,
                            source_values.shape,
                            source_values.dtype,
                            source_values,
                        )
                        arrays.append(source)
                        destination = _CudaArray(
                            stream,
                            (*shape, source_values.shape[2]),
                            source_values.dtype,
                        )
                        arrays.append(destination)
                        status = _CudaArray(stream, (shape[0] * shape[1],), np.uint8)
                        arrays.append(status)
                        source_bits = np.packbits(
                            source_validity.reshape(-1), bitorder="little"
                        )
                        mask = _CudaArray(
                            stream, source_bits.shape, np.uint8, source_bits
                        )
                        arrays.append(mask)
                        output_bits = _CudaArray(
                            stream, ((shape[0] * shape[1] + 7) // 8,), np.uint8,
                            np.full((shape[0] * shape[1] + 7) // 8, 0xa5, dtype=np.uint8),
                        )
                        arrays.append(output_bits)
                        execution = prepared.enqueue(
                            source,
                            destination,
                            status,
                            stream=stream,
                            source_validity=mask,
                            destination_validity=output_bits,
                        )
                        returned = execution.wait()
                        self.assertIs(returned[0], destination)
                        self.assertIs(returned[1], output_bits)
                        self.assertIs(returned[2], status)
                        oracle_values, oracle_validity, oracle_status = expected(
                            source_values,
                            source_validity,
                            nodata,
                            interpolation,
                            transform,
                            shape,
                        )
                        np.testing.assert_array_equal(destination.get(), oracle_values)
                        np.testing.assert_array_equal(
                            np.unpackbits(
                                output_bits.get(),
                                bitorder="little",
                                count=oracle_validity.size,
                            ).reshape(shape).astype(bool),
                            oracle_validity,
                        )
                        np.testing.assert_array_equal(
                            status.get().reshape(shape), oracle_status
                        )
                    finally:
                        if execution is not None:
                            execution.close()
                        if prepared is not None:
                            prepared.close()
                        plan.close()
                        for array in arrays:
                            array.close()
        finally:
            stream.close()

    @staticmethod
    def _plan(cugeo_raster, destination_shape=(1, 1)):
        web_mercator_x_at_three_degrees = 6_378_137.0 * np.deg2rad(3.0)
        return cugeo_raster.lowlevel.Reproject(
            destination_shape,
            destination_shape,
            np.uint16,
            source_transform=Affine.from_gdal(*(499_995.0, 10.0, 0.0, -5.0, 0.0, 10.0)),
            destination_transform=Affine.from_gdal(*(
                web_mercator_x_at_three_degrees - 5.0,
                10.0,
                0.0,
                -5.0,
                0.0,
                10.0,
            )),
            source_crs=32631,
            destination_crs=3857,
            output_fill=65_535,
        )

    def test_composed_projection_stays_on_device_and_samples_exactly(self):
        import cugeo.raster as cugeo_raster

        stream = _CudaRuntime()
        plan = self._plan(cugeo_raster)
        prepared = plan.prepare_cuda(maximum_pixels=1)
        execution = None
        arrays = []
        try:
            self.assertEqual(prepared.maximum_pixels, 1)
            source = _CudaArray(stream, (1, 1), np.uint16, [[42]])
            destination = _CudaArray(stream, (1, 1), np.uint16, [[65_535]])
            status = _CudaArray(stream, (1,), np.uint8, [255])
            scratch = _CudaArray(
                stream, (plan.cuda_scratch_bytes((1, 1)),), np.uint8
            )
            arrays = [source, destination, status, scratch]
            execution = prepared.enqueue(
                source,
                destination,
                status,
                scratch,
                stream=stream,
            )
            returned_destination, returned_validity, returned_status = execution.wait()
            self.assertIs(returned_destination, destination)
            self.assertIsNone(returned_validity)
            self.assertIs(returned_status, status)
            receipt = execution.compute_receipt
            self.assertEqual(receipt.host_to_device_transfer_bytes, 0)
            self.assertEqual(receipt.device_to_host_transfer_bytes, 0)
            np.testing.assert_array_equal(destination.get(), [[42]])
            np.testing.assert_array_equal(status.get(), [0])
        finally:
            if execution is not None:
                execution.close()
            prepared.close()
            plan.close()
            for array in arrays:
                array.close()
            stream.close()

    def test_tile_larger_than_prepared_capacity_is_rejected_before_enqueue(self):
        import cugeo.raster as cugeo_raster

        stream = _CudaRuntime()
        plan = self._plan(cugeo_raster, (1, 2))
        prepared = plan.prepare_cuda(maximum_pixels=1)
        arrays = []
        try:
            source = _CudaArray(stream, (1, 2), np.uint16, [[42, 43]])
            destination = _CudaArray(stream, (1, 2), np.uint16)
            status = _CudaArray(stream, (2,), np.uint8)
            scratch = _CudaArray(
                stream, (plan.cuda_scratch_bytes((1, 2)),), np.uint8
            )
            arrays = [source, destination, status, scratch]
            with self.assertRaisesRegex(ValueError, "prepared capacity is 1"):
                prepared.enqueue(
                    source,
                    destination,
                    status,
                    scratch,
                    stream=stream,
                )
        finally:
            prepared.close()
            plan.close()
            for array in arrays:
                array.close()
            stream.close()

    def test_affine_and_reproject_pixels_on_explicit_stream(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            for case in fixtures():
                for preserve in (False, True):
                    for layout in ("packed", "generic"):
                        for reproject in (case["reproject"],):
                            with self.subTest(case=case["name"], preserve=preserve,
                                              layout=layout, reproject=reproject):
                                run_case(self, case, preserve, layout, reproject, cp)

    def test_boolean_adapter_default_explicit_streams_and_context(self):
        import ctypes as ct
        import cupy as cp
        import numpy as np
        from cugeo.raster import _core
        from cugeo.raster._ffi.facade import library
        from cugeo.raster._ffi.structures import _ValidityIo
        from python_tests.sampling_policy_support import convert, extent, pointer

        for stream in (cp.cuda.Stream.null, cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
            with self.subTest(stream=stream.ptr), stream:
                backing = cp.full((3, 8), 17, dtype=cp.uint8)
                booleans = backing[:, 1:7:2]
                values = np.arange(9, dtype=np.uint8).reshape(3, 3) % 3 != 0
                booleans[:] = cp.asarray(values)
                bits = cp.full(2, 0xA5, dtype=cp.uint8)
                context = cp.cuda.driver.ctxGetCurrent()
                convert(booleans, bits, 0, context, stream.ptr)
                booleans[:] = 99
                convert(booleans, bits, 1, context, stream.ptr)
                consumed = booleans.copy()
                np.testing.assert_array_equal(cp.asnumpy(consumed), values)
                np.testing.assert_array_equal(cp.asnumpy(backing[:, ::2]), 17)
                expected_bits = np.packbits(values.ravel(), bitorder="little")
                expected_bits[-1] |= 0xA4
                np.testing.assert_array_equal(cp.asnumpy(bits), expected_bits)
                io = _ValidityIo(ct.sizeof(_ValidityIo), 0, 3, 0,
                    ct.cast(pointer(booleans), ct.POINTER(ct.c_uint8)), extent(booleans),
                    3, 3, *booleans.strides,
                    ct.cast(pointer(bits), ct.POINTER(ct.c_uint8)), bits.nbytes, 0, stream.ptr)
                error = _core._error()
                self.assertEqual(library().cugeo_raster_validity_convert(ct.byref(io), ct.byref(error)), 5)
                np.testing.assert_array_equal(cp.asnumpy(bits), expected_bits)

    def test_boolean_adapter_stream_async_completion(self):
        import threading
        import cupy as cp
        from python_tests.sampling_policy_support import convert

        with cp.cuda.Stream(non_blocking=True) as stream:
            booleans = cp.ones((4, 4), dtype=cp.uint8)
            bits = cp.zeros(2, dtype=cp.uint8)
            completed = cp.cuda.Event()
            convert(booleans, bits, 0, cp.cuda.driver.ctxGetCurrent(), stream.ptr)
            stream.synchronize()
            bits.fill(0)
            entered, release = threading.Event(), threading.Event()
            timed_out = []

            def hold_stream(_):
                entered.set()
                timed_out.append(not release.wait(10))

            stream.launch_host_func(hold_stream, None)
            try:
                self.assertTrue(entered.wait(10), "stream callback did not start")
                convert(booleans, bits, 0, cp.cuda.driver.ctxGetCurrent(), stream.ptr)
                completed.record(stream)
                self.assertFalse(completed.done)
            finally:
                release.set()
                completed.record(stream)
                completed.synchronize()
            self.assertEqual(timed_out, [False], "conversion waited on the blocked stream")
            self.assertTrue(completed.done)
            np.testing.assert_array_equal(cp.asnumpy(bits), [255, 255])

    def test_tile_origins(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            for case in fixtures():
                if not case["reproject"] and case["dtype"] == "uint16" and case["method"] == "bilinear":
                    for preserve in (False, True):
                        with self.subTest(case=case["name"], preserve=preserve):
                            run_case(self, case, preserve, "generic", cp=cp, origin=(1, 1))

    def test_boolean_adapter_general_disjoint_strides_and_read_aliases(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            check_boolean_layouts(self, cp, cp.cuda.driver.ctxGetCurrent(), stream.ptr)


class _RequiredCudaResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.successful_case = False

    def addSuccess(self, test):
        super().addSuccess(test)
        self.successful_case = True

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is None:
            self.successful_case = True


if __name__ == "__main__":
    runner = unittest.TextTestRunner(resultclass=_RequiredCudaResult, verbosity=2)
    program = unittest.main(exit=False, testRunner=runner)
    result = program.result
    if (os.environ.get("CUGEO_RASTER_RUN_CUDA_REPROJECT") == "1"
            and result.wasSuccessful() and not result.successful_case):
        print("required CUDA reprojection suite had no successful case", file=sys.stderr)
        sys.exit(1)
    sys.exit(0 if result.wasSuccessful() else 1)
