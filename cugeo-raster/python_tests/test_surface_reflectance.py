# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA checks against an independent forward radiative model."""

from __future__ import annotations

import ctypes as ct
import os
import unittest

import numpy as np
from cugeo.raster import CugeoRasterError, UnsupportedError
from cugeo.raster.extensions.sentinel2.surface_reflectance import AtmosphericCoefficients, toa_to_surface
from python_tests.test_layout_cuda_runtime import DeviceArray, Runtime


class CoefficientContractTests(unittest.TestCase):
    def test_cirrus_band_and_missing_provenance_are_invalid(self):
        for band, provenance in (("B10", "provider"), ("B04", " ")):
            with self.assertRaises(ValueError):
                AtmosphericCoefficients(band, None, None, None, provenance)


@unittest.skipUnless(
    os.environ.get("CUGEO_RASTER_RUN_SURFACE_REFLECTANCE") == "1",
    "requires a CUDA device and CUDA-enabled native library",
)
class _SurfaceReflectanceDeviceCase(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()
        self.stream = self.runtime.stream()
        self.arrays = []
        self.host_inputs = []
        self.runtime.runtime.cudaMemcpyAsync.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
            ct.c_void_p,
        ]
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.runtime.runtime.cudaStreamSynchronize(self.stream)
        for array in self.arrays:
            array.close()
        self.runtime.runtime.cudaStreamDestroy(self.stream)

    def device(self, values, dtype=np.float32, *, packed=False, upload=True):
        values = np.asarray(values, dtype=dtype)
        h, w = values.shape
        storage = values.copy() if packed else np.full((h, w * 2 + 3), 17, values.dtype)
        if not packed:
            storage[:, : w * 2 : 2] = values
        array = DeviceArray(
            self.runtime,
            values.shape,
            (storage.strides[0], values.itemsize * (1 if packed else 2)),
            storage.nbytes,
            producer_stream=int(self.stream.value),
        )
        array.interface["typestr"] = values.dtype.str
        self.arrays.append(array)
        self.host_inputs.append(storage)
        if upload:
            self.runtime._check(
                self.runtime.runtime.cudaMemcpyAsync(
                    array.pointer, storage.ctypes.data, storage.nbytes, 1, self.stream
                ),
                "input upload on caller stream",
            )
        return array

    def read(self, array):
        dtype = np.dtype(array.interface["typestr"])
        storage = np.frombuffer(array.download(), dtype=dtype)
        shape = array.interface["shape"]
        return np.ndarray(
            shape, dtype=dtype, buffer=storage, strides=array.interface["strides"]
        ).copy()

    def coefficients(self, path, transmission, albedo):
        return AtmosphericCoefficients(
            "B04", path, transmission, albedo, "independent forward model"
        )


class SurfaceReflectanceCudaTests(_SurfaceReflectanceDeviceCase):
    def test_forward_model_broadcast_strides_and_unclipped_range(self):
        surface = np.linspace(-0.25, 1.5, 17 * 257, dtype=np.float64).reshape(17, 257)
        path = np.linspace(0.01, 0.04, 257, dtype=np.float32)[None, :]
        transmission = np.linspace(0.3, 0.9, 17, dtype=np.float32)[:, None]
        albedo = np.array([[0.12]], np.float32)
        toa = (path + transmission * surface / (1 - albedo * surface)).astype(
            np.float32
        )
        inputs = [self.device(v) for v in (toa, path, transmission, albedo)]
        output = self.device(np.zeros_like(toa))
        result = toa_to_surface(
            inputs[0],
            self.coefficients(*inputs[1:]),
            out=output,
            stream=int(self.stream.value),
        )
        self.assertIs(result, output)
        np.testing.assert_allclose(self.read(output), surface, rtol=3e-6, atol=2e-7)
        storage = np.frombuffer(output.download(), dtype=np.float32).reshape(17, 517)
        np.testing.assert_array_equal(storage[:, 1:514:2], 17)
        np.testing.assert_array_equal(storage[:, 514:], 17)

    def test_invalid_domains_produce_nan(self):
        toa = np.array(
            [[np.nan, np.inf, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, -10, 0.2]], np.float32
        )
        path = np.array([[0, 0, -0.1, np.nan, 0, 0, 0, 0, 0, 0]], np.float32)
        transmission = np.array([[1, 1, 1, 1, 0, -1, 1, 1, 1, np.inf]], np.float32)
        albedo = np.array([[0, 0, 0, 0, 0, 0, -1, 1, 0.5, 0]], np.float32)
        inputs = [self.device(v) for v in (toa, path, transmission, albedo)]
        output = self.device(np.zeros_like(toa))
        toa_to_surface(
            inputs[0],
            self.coefficients(*inputs[1:]),
            out=output,
            stream=int(self.stream.value),
        )
        self.assertTrue(np.isnan(self.read(output)).all())

    def test_single_pixel_identity_and_empty_grid(self):
        toa = self.device([[1.25]])
        zero = self.device([[0]])
        one = self.device([[1]])
        output = self.device([[0]])
        coefficients = self.coefficients(zero, one, zero)
        toa_to_surface(toa, coefficients, out=output, stream=int(self.stream.value))
        np.testing.assert_array_equal(self.read(output), [[1.25]])
        toa.interface["shape"] = (0, 1)
        with self.assertRaises(ValueError):
            toa_to_surface(toa, coefficients, out=output, stream=int(self.stream.value))

    def test_mixed_precision_refusal_classes_and_host_inputs(self):
        for dtype in (np.float32, np.float64):
            toa = self.device([[0.2]], dtype=dtype)
            scalar = self.device([[0.1]])
            output = self.device([[0]])
            with (
                self.subTest(dtype=dtype, invalid="host"),
                self.assertRaises(TypeError),
            ):
                toa_to_surface(
                    np.array([[0.2]], dtype),
                    self.coefficients(scalar, scalar, scalar),
                    out=output,
                    stream=int(self.stream.value),
                )
            for change in ({"typestr": "<u2"}, {"typestr": "<f2"}, {"mask": object()}):
                invalid = self.device([[0.1]])
                invalid.interface.update(change)
                with (
                    self.subTest(dtype=dtype, change=change),
                    self.assertRaises(UnsupportedError),
                ):
                    toa_to_surface(
                        toa,
                        self.coefficients(invalid, scalar, scalar),
                        out=output,
                        stream=int(self.stream.value),
                    )

    def test_shape_dtype_mask_and_producer_stream_fail(self):
        toa = self.device(np.ones((2, 3)))
        scalar = self.device(np.ones((1, 1)))
        albedo = self.device(np.zeros((1, 1)))
        output = self.device(np.zeros((2, 3)))
        coefficients = self.coefficients(scalar, scalar, albedo)
        mismatch = self.device(np.ones((4, 1)))
        with self.assertRaises(CugeoRasterError) as failure:
            toa_to_surface(
                toa,
                self.coefficients(mismatch, scalar, albedo),
                out=output,
                stream=int(self.stream.value),
            )
        self.assertEqual(failure.exception.code, 1)
        self.runtime._check(self.runtime.runtime.cudaStreamSynchronize(self.stream), "complete producer uploads")
        for array in (toa, scalar, albedo, output):
            array.interface["stream"] = None
        for stream in (0, 1, 2):
            toa_to_surface(toa, coefficients, out=output, stream=stream)
            np.testing.assert_array_equal(self.read(output), np.zeros((2, 3), np.float32))
        toa.interface["stream"] = 1
        with self.assertRaises(ValueError):
            toa_to_surface(toa, coefficients, out=output, stream=int(self.stream.value))
        toa.interface["stream"] = int(self.stream.value)
        toa.interface["mask"] = object()
        with self.assertRaises(UnsupportedError):
            toa_to_surface(toa, coefficients, out=output, stream=int(self.stream.value))
        del toa.interface["mask"]
        toa.interface["typestr"] = "<u2"
        with self.assertRaises(UnsupportedError):
            toa_to_surface(toa, coefficients, out=output, stream=int(self.stream.value))


if __name__ == "__main__":
    unittest.main()
