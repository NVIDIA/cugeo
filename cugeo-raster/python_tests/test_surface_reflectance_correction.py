# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native corrections against independent finite-window/plane models."""

from __future__ import annotations

import numpy as np
from cugeo.raster import CugeoRasterError
from cugeo.raster.extensions.sentinel2.surface_reflectance import (
    RadiativeTerms,
    correct_surface,
    correction_workspace_bytes,
    quality_validity,
    terrain_coefficients,
    terrain_illumination,
)
from python_tests.test_surface_reflectance import _SurfaceReflectanceDeviceCase


def box_mean(data, size):
    """Independent finite normalized constant-boundary, Float32 axis passes."""
    weight = np.isfinite(data).astype(np.float32)
    total = np.where(np.isfinite(data), data, 0).astype(np.float32)
    before = size // 2
    for axis in (0, 1):
        results = []
        for field in (total, weight):
            output = np.zeros_like(field)
            for y in range(field.shape[0]):
                for x in range(field.shape[1]):
                    values = []
                    for d in range(-before, size - before):
                        yy, xx = (y + d, x) if axis == 0 else (y, x + d)
                        if 0 <= yy < field.shape[0] and 0 <= xx < field.shape[1]:
                            values.append(float(field[yy, xx]))
                    output[y, x] = sum(values) / size
            results.append(output)
        total, weight = results
    return np.where(weight > 0, total / np.maximum(weight, 1e-20), np.nan)


def correction_reference(
    toa, fields, sun, cosine, sky, mode, band, *, return_coefficients=False
):
    rad, ed, eb, td, tf, s = fields
    geometry_valid = (
        np.isfinite(sun)
        & (sun >= 0)
        & (sun <= 70)
        & np.isfinite(cosine)
        & np.isfinite(sky)
    )
    mu = np.cos(np.deg2rad(sun))
    path = np.pi * rad / (1000 * mu)
    tsun = eb / ((td + tf) * 1000)
    flux = eb * cosine + ed * (tsun * cosine / mu + (1 - tsun) * sky)
    horizontal = eb * mu + ed
    mean = np.full(toa.shape, 0.1, np.float32)
    for _ in range(3):
        denominator = flux + horizontal * mean * (1 - sky)
        if mode == "sequential":
            value = ((toa - path) * 1000 * mu / denominator).astype(np.float32)
        else:
            t = denominator / (1000 * mu)
            value = ((toa - path) / (t + s * (toa - path))).astype(np.float32)
        value = np.where(geometry_valid & np.isfinite(value), value, np.nan)
        mean = box_mean(value, 25)
    if return_coefficients:
        return tuple(np.where(geometry_valid, field, np.nan) for field in (path, t, s))
    if mode != "terrain":
        value = value + tf / td * (value - box_mean(value, 100))
    if mode == "sequential":
        value = value / (1 + s * value)
    if mode == "weak-brdf":
        beta = sun + np.where(sun < 45, 20, np.where(sun <= 55, 15, 10))
        value *= np.clip(
            (cosine / np.cos(np.deg2rad(beta))) ** (1 / 3 if band == "B8A" else 0.75),
            0.22,
            1,
        )
    return value


class SurfaceCorrectionCudaTests(_SurfaceReflectanceDeviceCase):
    def test_nonfinite_terrain_contributors_and_invalid_geometry(self):
        elevation = np.zeros((4, 5), np.float32)
        elevation[1, 2] = np.nan
        sun = np.full(elevation.shape, 30, np.float32)
        sun[0, 0] = 71
        azimuth = np.full(elevation.shape, 120, np.float32)
        azimuth[3, 4] = np.nan
        out = tuple(self.device(np.zeros(elevation.shape)) for _ in range(2))
        inputs = tuple(self.device(v) for v in (elevation, sun, azimuth))
        terrain_illumination(
            *inputs, pixel_spacing_m=(10, 10), out=out, stream=int(self.stream.value)
        )
        dy, dx = np.gradient(elevation, 10, 10)
        valid = np.isfinite(dx) & np.isfinite(dy) & (sun <= 70) & np.isfinite(azimuth)
        np.testing.assert_allclose(
            self.read(out[0]),
            np.where(valid, np.cos(np.pi / 6), np.nan),
            rtol=3e-6,
            equal_nan=True,
        )
        np.testing.assert_array_equal(self.read(out[1]), np.where(valid, 1, np.nan))
        for spacing, output in [
            ((float("nan"), 10), out),
        ]:
            with self.assertRaises(CugeoRasterError) as failure:
                terrain_illumination(
                    *inputs,
                    pixel_spacing_m=spacing,
                    out=output,
                    stream=int(self.stream.value),
                )
            self.assertEqual(failure.exception.code, 1)

    def test_terrain_coefficient_maps_match_independent_model(self):
        shape = (5, 7)
        y, x = np.mgrid[:5, :7]
        toa = (0.12 + x * 0.003 + y * 0.002).astype(np.float32)
        toa[2, 3] = np.nan
        fields = tuple(
            np.full(shape, value, np.float32) for value in (12, 25, 550, 0.7, 0.1, 0.12)
        )
        sun = np.full(shape, 30, np.float32)
        cosine = (0.6 + x * 0.02).astype(np.float32)
        sky = (0.8 + y * 0.01).astype(np.float32)
        sun[0, :5] = (-1, 71, np.nan, 0, 70)
        cosine[1, :3] = (np.nan, np.inf, -np.inf)
        sky[3, :3] = (np.nan, np.inf, -np.inf)
        output = tuple(self.device(np.zeros(shape, np.float32)) for _ in range(3))
        terms = RadiativeTerms(
            "B04", *(self.device(v) for v in fields), "external test provider"
        )
        work = self.device(
            np.zeros((1, correction_workspace_bytes(shape)), np.uint8),
            dtype=np.uint8,
            packed=True,
        )
        source = self.device(toa)
        result = terrain_coefficients(
            source,
            terms,
            self.device(sun),
            self.device(cosine),
            self.device(sky),
            solar_irradiance=1000,
            pixel_size_m=20,
            workspace=work,
            out=output,
            stream=int(self.stream.value),
        )
        expected = correction_reference(
            toa, fields, sun, cosine, sky, "terrain", "B04", return_coefficients=True
        )
        for actual, reference in zip(
            (result.path_reflectance, result.transmission, result.spherical_albedo),
            expected,
        ):
            np.testing.assert_allclose(
                self.read(actual), reference, rtol=3e-6, atol=2e-7, equal_nan=True
            )

    def test_quality_retains_clouds_and_rejects_every_other_component(self):
        planes = np.zeros((9, 3, 11), np.uint8)
        for i in range(9):
            planes[i, 1, i] = 1 << (i % 8)
        output = self.device(np.zeros((3, 11), np.uint8), dtype=np.uint8)
        quality_validity(
            [self.device(p, dtype=np.uint8) for p in planes],
            out=output,
            stream=int(self.stream.value),
        )
        expected = np.all(planes[:8] == 0, axis=0).astype(np.uint8)
        np.testing.assert_array_equal(self.read(output), expected)
        source = self.device(planes[0], dtype=np.uint8)
        quality_validity([source] * 9, out=output, stream=int(self.stream.value))
        np.testing.assert_array_equal(self.read(output), (planes[0] == 0).astype(np.uint8))

    def test_plane_illumination_central_and_horn_boundary_models(self):
        elevation = (
            np.arange(5, dtype=np.float32)[:, None] * 3
            + np.arange(7, dtype=np.float32)[None, :] * 2
        )
        for gradient in ("central", "horn"):
            cosine = self.device(np.zeros(elevation.shape))
            sky = self.device(np.zeros(elevation.shape))
            terrain_illumination(
                self.device(elevation),
                self.device([[30]]),
                self.device([[120]]),
                pixel_spacing_m=(10, 10),
                out=(cosine, sky),
                gradient=gradient,
                stream=int(self.stream.value),
            )
            gx = np.full(elevation.shape, 0.2)
            gy = np.full(elevation.shape, 0.3)
            if gradient == "horn":
                gx[:, [0, -1]] /= 2
                gy[[0, -1], :] /= 2
            norm = np.sqrt(1 + gx * gx + gy * gy)
            expected = np.maximum(
                0,
                (
                    np.cos(np.pi / 6)
                    - np.sin(np.pi / 6)
                    * (gx * np.sin(2 * np.pi / 3) - gy * np.cos(2 * np.pi / 3))
                )
                / norm,
            )
            np.testing.assert_allclose(
                self.read(cosine), expected, rtol=3e-6, atol=2e-7
            )
            np.testing.assert_allclose(
                self.read(sky), (1 + 1 / norm) / 2, rtol=3e-6, atol=2e-7
            )
        for gradient, dims in [("central", (1, 7)), ("horn", (1, 1))]:
            out = tuple(self.device(np.zeros(dims)) for _ in range(2))
            if gradient == "central":
                with self.assertRaises(CugeoRasterError) as failure:
                    terrain_illumination(
                        self.device(np.zeros(dims)),
                        self.device([[30]]),
                        self.device([[120]]),
                        pixel_spacing_m=(10, 10),
                        out=out,
                        gradient=gradient,
                        stream=int(self.stream.value),
                    )
                self.assertEqual(failure.exception.code, 1)
            else:
                terrain_illumination(
                    self.device(np.zeros(dims)),
                    self.device([[30]]),
                    self.device([[120]]),
                    pixel_spacing_m=(10, 10),
                    out=out,
                    gradient=gradient,
                    stream=int(self.stream.value),
                )
                np.testing.assert_allclose(
                    self.read(out[0]), np.cos(np.pi / 6), rtol=3e-6
                )
                np.testing.assert_array_equal(self.read(out[1]), 1)

    def test_terrain_adjacency_sequential_and_weak_brdf_match_independent_model(self):
        shape = (7, 9)
        toa = np.linspace(-0.05, 1.5, np.prod(shape), dtype=np.float32).reshape(shape)
        toa[2, 3] = np.nan
        fields = [np.full(shape, v, np.float32) for v in (3, 100, 700, 0.8, 0.1, 0.12)]
        sun = np.full(shape, 30, np.float32)
        cosine = np.linspace(0, 0.9, np.prod(shape), dtype=np.float32).reshape(shape)
        sky = np.full(shape, 0.8, np.float32)
        for mode, band in [
            ("terrain", "B04"),
            ("adjacency", "B04"),
            ("sequential", "B04"),
            ("weak-brdf", "B04"),
            ("weak-brdf", "B8A"),
        ]:
            terms = RadiativeTerms(
                band, *[self.device(v) for v in fields], "independent radiative model"
            )
            output = self.device(np.zeros(shape))
            size = correction_workspace_bytes(shape)
            workspace = self.device(
                np.zeros((1, size)), dtype=np.uint8, packed=True, upload=False
            )
            correct_surface(
                self.device(toa),
                terms,
                self.device(sun),
                self.device(cosine),
                self.device(sky),
                solar_irradiance=1000,
                pixel_size_m=20,
                correction=mode,
                workspace=workspace,
                out=output,
                stream=int(self.stream.value),
            )
            expected = correction_reference(toa, fields, sun, cosine, sky, mode, band)
            np.testing.assert_allclose(
                self.read(output), expected, rtol=3e-6, atol=2e-7, equal_nan=True
            )
        short = self.device(np.zeros((1, size - 1)), dtype=np.uint8, packed=True)
        with self.assertRaises(CugeoRasterError) as failure:
            correct_surface(
                self.device(toa),
                terms,
                self.device(sun),
                self.device(cosine),
                self.device(sky),
                solar_irradiance=1000,
                pixel_size_m=20,
                correction="adjacency",
                workspace=short,
                out=output,
                stream=int(self.stream.value),
            )
        self.assertEqual(failure.exception.code, 3)

    def test_box_scans_cross_block_boundary_and_all_invalid_remain_nan(self):
        for shape in ((1, 257), (257, 1)):
            toa = np.linspace(0.05, 0.7, np.prod(shape), dtype=np.float32).reshape(
                shape
            )
            fields = [
                np.full(shape, v, np.float32) for v in (3, 100, 700, 0.8, 0.1, 0.12)
            ]
            sun = np.full(shape, 30, np.float32)
            cosine = np.full(shape, 0.6, np.float32)
            sky = np.full(shape, 0.8, np.float32)
            terms = RadiativeTerms(
                "B04",
                *[self.device([[v]]) for v in (3, 100, 700, 0.8, 0.1, 0.12)],
                "independent radiative model",
            )
            workspace = self.device(
                np.zeros((1, correction_workspace_bytes(shape))),
                dtype=np.uint8,
                packed=True,
                upload=False,
            )
            output = self.device(np.zeros(shape))
            for values in (toa, np.full(shape, np.nan, np.float32)):
                correct_surface(
                    self.device(values),
                    terms,
                    self.device([[30]]),
                    self.device([[0.6]]),
                    self.device([[0.8]]),
                    solar_irradiance=1000,
                    pixel_size_m=20,
                    correction="adjacency",
                    workspace=workspace,
                    out=output,
                    stream=int(self.stream.value),
                )
                expected = correction_reference(
                    values, fields, sun, cosine, sky, "adjacency", "B04"
                )
                np.testing.assert_allclose(
                    self.read(output), expected, rtol=3e-6, atol=2e-7, equal_nan=True
                )
