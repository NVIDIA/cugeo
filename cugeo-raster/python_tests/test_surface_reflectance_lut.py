# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier host layout oracle and on-demand CUDA atmospheric-table checks."""

from __future__ import annotations

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from cugeo.raster import CugeoRasterError, UnsupportedError
from cugeo.raster.extensions.sentinel2.surface_reflectance import (
    AtmosphericCoefficients,
    AtmosphericLUT,
    Sen2CorLUT,
    encode_l2a,
    read_sen2cor_lut,
    toa_to_surface,
)
from python_tests.test_surface_reflectance import _SurfaceReflectanceDeviceCase


def fixture_bytes(bands=4):
    raw = np.zeros((bands, 8, 8, 104), dtype=">f4")
    for band in range(bands):
        for v, visibility in enumerate((5, 7, 10, 15, 23, 40, 80, 120)):
            for z in range(8):
                raw[band, v, z, :2] = (z * 10, visibility)
                for h in range(6):
                    terms = np.array(
                        [
                            0.01 + 0.003 * v + 0.001 * z + 0.002 * h + 0.0005 * band,
                            5 + 0.2 * v + 0.3 * z + 0.4 * h,
                            80 + v + z + h,
                            0.7 + 0.002 * v,
                            0.1 + 0.001 * z,
                            0.12 + 0.001 * h,
                        ]
                    )
                    block = raw[band, v, z, 2 + h * 17 : 2 + (h + 1) * 17]
                    block[:6] = terms
                    block[6:10] = terms[1:5] + 0.01
                    block[10:17] = terms[0] + 0.001 + 0.0001 * np.arange(7)
    return raw.tobytes()


class HostLutTests(unittest.TestCase):
    def test_literal_angular_columns_and_rejected_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "external.atm"
            path.write_bytes(fixture_bytes())
            values = read_sen2cor_lut(path, band="B04", resolution=10).reshape(
                8, 8, 8, 2, 7, 6
            )
            expected = [
                (
                    0.01
                    + 0.003 * 2
                    + 0.001 * 3
                    + 0.002 * 1
                    + 0.0005 * 2
                    + 0.001
                    + 0.0001 * 4
                )
                * 10,
                (5 + 0.2 * 2 + 0.3 * 3 + 0.4 + 0.01) * 10,
                (80 + 2 + 3 + 1 + 0.01) * 10,
                0.7 + 0.002 * 2 + 0.01,
                0.1 + 0.001 * 3 + 0.01,
                0.121,
            ]
            np.testing.assert_allclose(
                values[2, 3, 1, 1, 4], expected, rtol=2e-7, atol=1e-7
            )
            for content in (fixture_bytes()[:-1], fixture_bytes() + b"\0", b""):
                path.write_bytes(content)
                with self.assertRaises(CugeoRasterError) as failure:
                    read_sen2cor_lut(path, band="B04", resolution=10)
                self.assertEqual(failure.exception.code, 1)


class LutCudaTests(_SurfaceReflectanceDeviceCase):
    def lut(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "external.atm"
        path.write_bytes(fixture_bytes())
        return Sen2CorLUT(
            path,
            band="B04",
            resolution=10,
            spacecraft="S2B",
            out=self.device(np.zeros(Sen2CorLUT.table_shape), packed=True),
            stream=int(self.stream.value),
        )

    def test_capture_upload_rejection_preserves_typed_error_and_live_stream(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "external.atm"
        path.write_bytes(fixture_bytes())
        output = self.device(np.zeros(Sen2CorLUT.table_shape), packed=True)
        runtime = self.runtime.runtime
        runtime.cudaStreamBeginCapture.argtypes = [ct.c_void_p, ct.c_int]
        runtime.cudaStreamIsCapturing.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int)]
        runtime.cudaStreamEndCapture.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        runtime.cudaGraphDestroy.argtypes = [ct.c_void_p]
        self.runtime._check(runtime.cudaStreamSynchronize(self.stream), "ready capture")
        self.runtime._check(runtime.cudaStreamBeginCapture(self.stream, 1), "begin capture")
        graph = ct.c_void_p()
        try:
            with self.assertRaises(CugeoRasterError) as failure:
                Sen2CorLUT(
                    path,
                    band="B04",
                    resolution=10,
                    spacecraft="S2B",
                    out=output,
                    stream=int(self.stream.value),
                )
            self.assertEqual(failure.exception.code, 6)
            state = ct.c_int()
            self.runtime._check(
                runtime.cudaStreamIsCapturing(self.stream, ct.byref(state)),
                "capture state",
            )
            self.assertEqual(state.value, 1)
        finally:
            status = runtime.cudaStreamEndCapture(self.stream, ct.byref(graph))
            if graph.value:
                self.runtime._check(runtime.cudaGraphDestroy(graph), "destroy graph")
            self.runtime._check(status, "end capture")
        np.testing.assert_array_equal(self.read(output), 0)
        Sen2CorLUT(
            path,
            band="B04",
            resolution=10,
            spacecraft="S2B",
            out=output,
            stream=int(self.stream.value),
        )
        np.testing.assert_array_equal(
            self.read(output), read_sen2cor_lut(path, band="B04", resolution=10)
        )

    def test_upload_preserves_other_stream_captures_and_ambient_mode(self):
        runtime = self.runtime.runtime
        runtime.cudaStreamBeginCapture.argtypes = [ct.c_void_p, ct.c_int]
        runtime.cudaStreamEndCapture.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        runtime.cudaGraphDestroy.argtypes = [ct.c_void_p]
        runtime.cudaThreadExchangeStreamCaptureMode.argtypes = [ct.POINTER(ct.c_int)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "external.atm"
            path.write_bytes(fixture_bytes())
            # The decoding oracle is checked independently by HostLutTests.
            expected = read_sen2cor_lut(path, band="B04", resolution=10)
            for capture_mode, other_thread in ((0, False), (0, True), (1, False)):
                for ambient_mode in (0, 1, 2):
                    with self.subTest(capture=capture_mode, thread=other_thread, ambient=ambient_mode):
                        output = self.device(np.zeros(Sen2CorLUT.table_shape), packed=True)
                        self.runtime._check(runtime.cudaStreamSynchronize(self.stream), "ready output")
                        other = self.runtime.stream()
                        previous = ct.c_int(ambient_mode)
                        self.runtime._check(runtime.cudaThreadExchangeStreamCaptureMode(ct.byref(previous)), "set ambient")
                        started, release = threading.Event(), threading.Event()

                        def begin():
                            self.runtime._check(runtime.cudaStreamBeginCapture(other, capture_mode), "begin other capture")

                        def end():
                            graph = ct.c_void_p()
                            self.runtime._check(runtime.cudaStreamEndCapture(other, ct.byref(graph)), "end other capture")
                            self.runtime._check(runtime.cudaGraphDestroy(graph), "destroy other graph")

                        def capture_worker():
                            try:
                                begin()
                            finally:
                                started.set()
                            if not release.wait(30):
                                raise RuntimeError("capture release was not signaled")
                            end()

                        try:
                            with ThreadPoolExecutor(max_workers=1) as executor:
                                if other_thread:
                                    pending = executor.submit(capture_worker)
                                    self.assertTrue(started.wait(30), "other capture did not start")
                                    if pending.done():
                                        pending.result()
                                else:
                                    begin()
                                try:
                                    Sen2CorLUT(
                                        path, band="B04", resolution=10, spacecraft="S2B",
                                        out=output, stream=int(self.stream.value),
                                    )
                                    observed = ct.c_int(ambient_mode)
                                    self.runtime._check(runtime.cudaThreadExchangeStreamCaptureMode(ct.byref(observed)), "observe ambient")
                                    self.assertEqual(observed.value, ambient_mode)
                                finally:
                                    if other_thread:
                                        release.set()
                                        pending.result(timeout=30)
                                    else:
                                        end()
                            np.testing.assert_array_equal(self.read(output), expected)
                        finally:
                            self.runtime._check(runtime.cudaThreadExchangeStreamCaptureMode(ct.byref(previous)), "restore ambient")
                            self.runtime._check(runtime.cudaStreamDestroy(other), "destroy other stream")

    def test_interpolation_normalization_and_inversion_against_analytic_model(self):
        lut = self.lut()
        vis = np.array([[13, 23, 120, 5]], np.float32)
        sun = np.array([[25], [70]], np.float32)
        height = np.array([[3.0, 3.25, 3.5, 100]], np.float32)
        view = np.array([[7]], np.float32)
        azimuth = np.array([[75]], np.float32)
        outputs = tuple(self.device(np.zeros((2, 4))) for _ in range(6))
        terms = lut.sample(
            visibility_km=self.device(vis),
            solar_zenith_deg=self.device(sun),
            elevation_km=self.device(height),
            view_zenith_deg=self.device(view),
            relative_azimuth_deg=self.device(azimuth),
            out=outputs,
            stream=int(self.stream.value),
        )
        vi = np.interp(vis, [5, 7, 10, 15, 23, 40, 80, 120], np.arange(8))
        zi = sun / 10
        hi = 2 * np.minimum(height, 3.5)
        expected_path = (
            0.01
            + 0.003 * vi
            + 0.001 * zi
            + 0.002 * hi
            + 0.0005 * 2
            + 0.7 * (0.001 + 0.0001 * 2.5)
        ) * 10
        expected_diffuse = (5 + 0.2 * vi + 0.3 * zi + 0.4 * hi + 0.7 * 0.01) * 10
        expected_beam = (80 + vi + zi + hi + 0.7 * 0.01) * 10
        np.testing.assert_allclose(
            self.read(terms.path_radiance), expected_path, rtol=4e-7, atol=1e-7
        )
        np.testing.assert_allclose(
            self.read(terms.diffuse_flux), expected_diffuse, rtol=4e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            self.read(terms.beam_flux), expected_beam, rtol=4e-7, atol=1e-5
        )
        coefficient_outputs = tuple(self.device(np.zeros((2, 4))) for _ in range(3))
        coefficients = terms.coefficients(
            1500,
            self.device(sun),
            out=coefficient_outputs,
            stream=int(self.stream.value),
        )
        mu = np.cos(np.deg2rad(sun.astype(np.float64)))
        p = np.pi * expected_path / (1500 * mu)
        t = (expected_diffuse + expected_beam * mu) / (1500 * mu)
        s = 0.12 + 0.001 * hi
        np.testing.assert_allclose(
            self.read(coefficients.path_reflectance), p, rtol=5e-7, atol=1e-9
        )
        np.testing.assert_allclose(
            self.read(coefficients.transmission), t, rtol=5e-7, atol=1e-7
        )
        surface = np.linspace(-0.1, 1.2, 8).reshape(2, 4)
        toa = self.device(p + t * surface / (1 - s * surface))
        output = self.device(np.zeros((2, 4)))
        toa_to_surface(toa, coefficients, out=output, stream=int(self.stream.value))
        np.testing.assert_allclose(self.read(output), surface, rtol=3e-6, atol=2e-7)

    def test_invalid_coordinates_height_clamp_and_disjoint_outputs(self):
        lut = self.lut()
        vis = self.device([[23, 23, 23, 23, 23]])
        sun = self.device([[30, 30, 30, 30, 30]])
        height = self.device([[3.5, 100, -0.1, np.nan, 0]])
        view = self.device([[5, 5, 5, 5, 11]])
        azimuth = self.device([[90]])
        outputs = tuple(self.device(np.zeros((1, 5))) for _ in range(6))
        terms = lut.sample(
            visibility_km=vis,
            solar_zenith_deg=sun,
            elevation_km=height,
            view_zenith_deg=view,
            relative_azimuth_deg=azimuth,
            out=outputs,
            stream=int(self.stream.value),
        )
        vi, zi, hi, band, view_weight, ai = 4, 3, 7, 2, 0.5, 3
        expected = (
            (
                0.01
                + 0.003 * vi
                + 0.001 * zi
                + 0.002 * hi
                + 0.0005 * band
                + view_weight * (0.001 + 0.0001 * ai)
            )
            * 10,
            (5 + 0.2 * vi + 0.3 * zi + 0.4 * hi + view_weight * 0.01) * 10,
            (80 + vi + zi + hi + view_weight * 0.01) * 10,
            0.7 + 0.002 * vi + view_weight * 0.01,
            0.1 + 0.001 * zi + view_weight * 0.01,
            0.12 + 0.001 * hi,
        )
        for array, value in zip(outputs, expected):
            values = self.read(array)
            np.testing.assert_allclose(values[0, :2], value, rtol=5e-7, atol=1e-7)
            self.assertEqual(values[0, 0], values[0, 1])
            self.assertTrue(np.isnan(values[0, 2:]).all())
        with self.assertRaises(CugeoRasterError) as failure:
            terms.coefficients(0, sun, out=outputs[:3], stream=int(self.stream.value))
        self.assertEqual(failure.exception.code, 1)

    def test_l2a_encoding_ties_range_nodata_and_padding(self):
        values = np.array(
            [
                [
                    0,
                    0.5,
                    1.5,
                    2.5,
                    -0.5,
                    -5,
                    65534.5,
                    65535.5,
                    1e20,
                    np.nan,
                    np.inf,
                    -np.inf,
                ]
            ],
            np.float32,
        )
        source = self.device(values)
        output = self.device(np.zeros(values.shape), dtype=np.uint16)
        encode_l2a(
            source,
            out=output,
            stream=int(self.stream.value),
            quantification=1,
            offset=0,
        )
        expected = np.array(
            [[1, 1, 2, 2, 1, 1, 65534, 65535, 65535, 0, 0, 0]], np.uint16
        )
        np.testing.assert_array_equal(self.read(output), expected)
        for quantification, offset in ((0, 0), (np.inf, 0), (1, np.nan)):
            with self.assertRaises(CugeoRasterError) as failure:
                encode_l2a(
                    source,
                    out=output,
                    stream=int(self.stream.value),
                    quantification=quantification,
                    offset=offset,
                )
            self.assertEqual(failure.exception.code, 1)


if __name__ == "__main__":
    unittest.main()


class GenericAtmosphericLutCudaTests(_SurfaceReflectanceDeviceCase):
    def test_nonuniform_axes_one_through_six_against_ndimage(self):
        import cupy as cp
        from cupyx.scipy.ndimage import map_coordinates

        for dimensions in range(1, 7):
            axes = {
                f"axis_{i}": np.array([-0.2, 0.3, 1.7, 4.2][: 2 + i % 3], np.float64)
                for i in range(dimensions)
            }
            lattice = np.meshgrid(*axes.values(), indexing="ij")
            base = sum((i + 1) * a for i, a in enumerate(lattice))
            host = np.stack(
                (
                    0.02 + 0.001 * np.sin(base),
                    0.8 + 0.01 * np.cos(base),
                    0.1 + 0.002 * base,
                ),
                axis=-1,
            )
            for dtype, device_provider in (
                (t, d) for t in (np.float32, np.float64) for d in (False, True)
            ):
                values = host.astype(dtype)
                with (
                    self.subTest(dimensions=dimensions, dtype=dtype),
                    cp.cuda.ExternalStream(int(self.stream.value)),
                ):
                    coordinates = {}
                    for i, (name, axis) in enumerate(axes.items()):
                        coordinates[name] = (
                            np.linspace(axis[0], axis[-1], 335)
                            .reshape(5, 67)
                            .astype(np.float32 if i % 2 else np.float64)
                        )
                    coordinates["axis_0"][0, 1] = np.nan
                    coordinates["axis_0"][0, 2] = 100
                    inputs = {
                        n: self.device(v, dtype=v.dtype) for n, v in coordinates.items()
                    }
                    output = tuple(
                        self.device(np.empty((5, 67), dtype), dtype=dtype)
                        for _ in range(3)
                    )
                    constructor = (
                        AtmosphericLUT.from_device
                        if device_provider
                        else AtmosphericLUT.from_host
                    )
                    with constructor(
                        band="B04",
                        axes=axes,
                        values=cp.asarray(values) if device_provider else values,
                        provenance="independent ndimage model",
                        stream=int(self.stream.value),
                    ) as lut:
                        coefficients = lut.sample(
                            inputs, out=output, stream=int(self.stream.value)
                        )
                        valid = np.ones((5, 67), bool)
                        positions = []
                        for (name, axis), q in zip(axes.items(), coordinates.values()):
                            valid &= np.isfinite(q) & (q >= axis[0]) & (q <= axis[-1])
                            positions.append(np.interp(q, axis, np.arange(axis.size)))
                        positions = np.stack(positions)
                        positions[:, ~valid] = 0
                        for k, actual in enumerate(
                            (
                                coefficients.path_reflectance,
                                coefficients.transmission,
                                coefficients.spherical_albedo,
                            )
                        ):
                            expected = map_coordinates(
                                cp.asarray(values[..., k]),
                                cp.asarray(positions),
                                order=1,
                                prefilter=False,
                                mode="constant",
                                cval=cp.nan,
                            ).get()
                            expected[~valid] = np.nan
                            np.testing.assert_allclose(
                                self.read(actual),
                                expected,
                                rtol=2e-6 if dtype == np.float32 else 3e-13,
                                atol=2e-7 if dtype == np.float32 else 3e-14,
                                equal_nan=True,
                            )
                        with self.assertRaises(ValueError):
                            lut.sample({}, out=output, stream=int(self.stream.value))

    def test_lut_finite_extreme_axis_preserves_linear_positions(self):
        axis = np.array([-1e308, 1e308])
        positions = np.array([[0.0, 0.25, 0.5, 0.75, 1.0]])
        values = np.array([[0.0, 1.0, 0.0], [1.0, 3.0, 0.5]])
        with AtmosphericLUT.from_host(
            band="B04",
            axes={"coordinate": axis},
            values=values,
            provenance="analytic linear ramp",
            stream=int(self.stream.value),
        ) as lut:
            output = tuple(
                self.device(np.zeros((1, 5)), dtype=np.float64) for _ in range(3)
            )
            lut.sample(
                {
                    "coordinate": self.device(
                        [[-1e308, -5e307, 0, 5e307, 1e308]], dtype=np.float64
                    )
                },
                out=output,
                stream=int(self.stream.value),
            )
            for component, actual in enumerate(output):
                expected = (
                    values[0, component] * (1 - positions)
                    + values[1, component] * positions
                )
                np.testing.assert_allclose(
                    self.read(actual), expected, rtol=2e-15, atol=0
                )

    def test_lut_sampling_covers_capped_grid_stride_tail(self):
        import cupy as cp

        count = 65535 * 256 + 259
        axis = np.array([0.0, 1.0, 3.0])
        values = np.array(
            [[0.01, 0.8, 0.1], [0.013, 0.79, 0.11], [0.019, 0.77, 0.13]], np.float32
        )
        with cp.cuda.ExternalStream(int(self.stream.value)):
            query = cp.linspace(0, 3, count, dtype=cp.float32).reshape(1, count)
            query[0, -3:] = cp.asarray([-1, np.nan, 10], cp.float32)
            output = tuple(cp.full(query.shape, cp.nan, cp.float32) for _ in range(3))
            with AtmosphericLUT.from_host(
                band="B04",
                axes={"state": axis},
                values=values,
                provenance="independent NumPy interpolation",
                stream=int(self.stream.value),
            ) as lut:
                lut.sample({"state": query}, out=output, stream=int(self.stream.value))
                q = query.get()[0].astype(np.float64)
                valid = np.isfinite(q) & (q >= axis[0]) & (q <= axis[-1])
                for k, actual in enumerate(output):
                    expected = np.interp(q, axis, values[:, k])
                    expected[~valid] = np.nan
                    np.testing.assert_allclose(
                        actual.get()[0], expected, rtol=2e-6, atol=2e-7, equal_nan=True
                    )

    def test_device_lut_owns_copy_and_coordinates_broadcast(self):
        import cupy as cp
        from cupyx.scipy.ndimage import map_coordinates

        axes = {
            "water_vapour_cm": np.array([0.2, 1.0, 3.0]),
            "aot550": np.array([0.01, 0.1, 0.4]),
        }
        x, y = np.meshgrid(*axes.values(), indexing="ij")
        for dtype in (np.float32, np.float64):
            values = np.stack(
                (
                    0.01 + 0.001 * x * y,
                    0.8 - 0.01 * x - 0.03 * y,
                    0.1 + 0.002 * x + 0.01 * y,
                ),
                axis=-1,
            ).astype(dtype)
            with (
                cp.cuda.ExternalStream(int(self.stream.value)),
                self.subTest(dtype=dtype),
            ):
                table = cp.asarray(values)
                with self.assertRaises(UnsupportedError):
                    AtmosphericLUT.from_device(
                        band="B04",
                        axes=axes,
                        values=table.transpose(1, 0, 2),
                        provenance="unsupported device layout",
                        stream=int(self.stream.value),
                    )
                qx = cp.asarray(np.array([[0.2], [0.7], [3.0]]), dtype=cp.float64)
                qy = cp.asarray(
                    np.array([[0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]]), dtype=cp.float32
                )
                out = tuple(cp.empty((3, 7), dtype=dtype) for _ in range(3))
                with AtmosphericLUT.from_device(
                    band="B04",
                    axes=axes,
                    values=table,
                    provenance="independent device LUT",
                    stream=int(self.stream.value),
                ) as lut:
                    table.fill(99)
                    lut.sample(
                        {"water_vapour_cm": qx, "aot550": qy},
                        out=out,
                        stream=int(self.stream.value),
                    )
                    a, b = np.broadcast_arrays(qx.get(), qy.get())
                    valid = (b.astype(np.float64) <= axes["aot550"][-1]) & (
                        b.astype(np.float64) >= axes["aot550"][0]
                    )
                    positions = np.array(
                        [
                            np.interp(a, axes["water_vapour_cm"], [0, 1, 2]),
                            np.interp(b, axes["aot550"], [0, 1, 2]),
                        ]
                    )
                    for k, actual in enumerate(out):
                        expected = map_coordinates(
                            cp.asarray(values[..., k]),
                            cp.asarray(positions),
                            order=1,
                            prefilter=False,
                            mode="constant",
                            cval=cp.nan,
                        ).get()
                        expected[~valid] = np.nan
                        np.testing.assert_allclose(
                            actual.get(),
                            expected,
                            rtol=2e-6 if dtype == np.float32 else 3e-13,
                            atol=2e-7 if dtype == np.float32 else 3e-14,
                            equal_nan=True,
                        )

    def test_float64_and_mixed_atmospheric_input_promotions(self):
        raw = [
            np.array([[0, 0.12, np.nan, 0.4, -0.1, 0.1, 0.5, 0.7]]),
            np.array([[1, 0.02, 0.02, -0.01, 0.02, 0.02, 0.02, 0.02]]),
            np.array([[0.5000000001, 0.7, 0.7, 0.7, 0.7, 0, 0.7, 0.7]]),
            np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 1, 0.1]]),
        ]
        for mask in range(16):
            arrays = [
                a.astype(np.float64 if mask & (1 << i) else np.float32)
                for i, a in enumerate(raw)
            ]
            toa, path, transmission, albedo = arrays
            delta = toa - path
            denominator = transmission + albedo * delta
            valid = (
                np.isfinite(toa)
                & np.isfinite(path)
                & np.isfinite(transmission)
                & np.isfinite(albedo)
                & (path >= 0)
                & (transmission > 0)
                & (albedo >= 0)
                & (albedo < 1)
                & np.isfinite(denominator)
                & (denominator > 0)
            )
            expected = np.full(toa.shape, np.nan, np.float32)
            np.divide(delta, denominator, out=expected, where=valid)
            inputs = [self.device(v, dtype=v.dtype) for v in arrays]
            out = self.device(np.empty(toa.shape, np.float32))
            with self.subTest(mask=mask):
                toa_to_surface(
                    inputs[0],
                    AtmosphericCoefficients(
                        "B04", *inputs[1:], "independent promoted forward relation"
                    ),
                    out=out,
                    stream=int(self.stream.value),
                )
                np.testing.assert_allclose(
                    self.read(out), expected, rtol=3e-6, atol=2e-7, equal_nan=True
                )

    def test_generic_lut_metadata_and_zero_weight_nan_corners(self):
        import cupy as cp
        from cupyx.scipy.ndimage import map_coordinates

        axes = {"water_vapour_cm": (0.0, 1.0, 3.0)}
        values = np.array(
            [[0.01, 0.8, 0.1], [np.nan, np.nan, np.nan], [0.03, 0.7, 0.2]], np.float64
        )
        with cp.cuda.ExternalStream(int(self.stream.value)):
            coords = self.device([[0.0, 0.5, 1.0, 2.0, 3.0]], dtype=np.float64)
            output = tuple(
                self.device(np.empty((1, 5)), dtype=np.float64) for _ in range(3)
            )
            with AtmosphericLUT.from_host(
                band="B04",
                axes=axes,
                values=values,
                provenance="zero-weight ndimage reference",
                stream=int(self.stream.value),
            ) as lut:
                lut.sample(
                    {"water_vapour_cm": coords},
                    out=output,
                    stream=int(self.stream.value),
                )
                for k, actual in enumerate(output):
                    expected = map_coordinates(
                        cp.asarray(values[:, k]),
                        cp.asarray([[0, 0.5, 1, 1.5, 2]]),
                        order=1,
                        prefilter=False,
                        mode="constant",
                        cval=cp.nan,
                    ).get()[None, :]
                    np.testing.assert_allclose(
                        self.read(actual), expected, rtol=0, atol=1e-14, equal_nan=True
                    )
        for invalid in (
            {"axes": {"water_vapour_cm": (0.0, 0.0, 3.0)}},
            {"provenance": " "},
            {"band": "B10"},
        ):
            with self.assertRaises(CugeoRasterError) as failure:
                AtmosphericLUT.from_host(
                    **(
                        {
                            "band": "B04",
                            "axes": axes,
                            "values": values,
                            "provenance": "metadata checks",
                            "stream": int(self.stream.value),
                        }
                        | invalid
                    )
                )
            self.assertEqual(failure.exception.code, 1)
