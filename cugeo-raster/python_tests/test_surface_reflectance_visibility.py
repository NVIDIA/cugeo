# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier workspace contracts and on-demand DDV analytic/convolution checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from cugeo.raster import CugeoRasterError
from cugeo.raster.extensions.sentinel2.surface_reflectance import (
    Sen2CorLUT,
    correction_workspace_bytes,
    retrieve_visibility,
    visibility_workspace_bytes,
)
from python_tests.test_surface_reflectance import _SurfaceReflectanceDeviceCase
from python_tests.test_surface_reflectance_lut import fixture_bytes


def transfer(vis):
    index = np.interp(vis, [5, 7, 10, 15, 23, 40, 80, 120], np.arange(8))
    mu = np.cos(np.deg2rad(30.0))
    return np.pi * (0.08 - 0.008 * index) * 10 / (1000 * mu), (100 + 800 * mu) / (
        1000 * mu
    )


def smooth(values, pixel_size):
    sigma = 1000 / pixel_size / 6
    radius = int(3 * sigma + 0.5)
    distance = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (distance / sigma) ** 2)
    weights /= weights.sum()
    result = values.astype(np.float64)
    for axis in (1, 0):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (radius, radius)
        extended = np.pad(result, pads, mode="symmetric")
        result = np.apply_along_axis(
            lambda a: np.convolve(a, weights, mode="valid"), axis, extended
        )
    return result


class WorkspaceContractTests(unittest.TestCase):
    def test_workspace_shapes_require_positive_addressable_integers(self):
        for query in (
            lambda shape: visibility_workspace_bytes(shape, 20),
            correction_workspace_bytes,
        ):
            for shape in ((), (7,), (7, 9, 1), None):
                with (
                    self.subTest(query=query, shape=shape),
                    self.assertRaises(ValueError),
                ):
                    query(shape)
            for invalid in (
                -1,
                0,
                1.5,
                "7",
                True,
                np.bool_(True),
                2**63,
                np.uint64(2**63),
                2**64 + 7,
            ):
                for shape in ((invalid, 9), (7, invalid)):
                    with (
                        self.subTest(query=query, shape=shape),
                        self.assertRaises(ValueError),
                    ):
                        query(shape)

    def test_workspace_integer_shapes_and_resource_overflow(self):
        for query in (
            lambda shape: visibility_workspace_bytes(shape, 20),
            correction_workspace_bytes,
        ):
            self.assertEqual(query((np.int64(7), np.int32(9))), query((7, 9)))
            self.assertGreater(query((1, 1)), 0)
            with self.assertRaises(CugeoRasterError) as failure:
                query((2**62, 4))
            self.assertEqual(failure.exception.code, 8)


class DdvCudaTests(_SurfaceReflectanceDeviceCase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "atmosphere.atm"
        raw = (
            np.frombuffer(fixture_bytes(12), dtype=">f4").copy().reshape(12, 8, 8, 104)
        )
        for v in range(8):
            for h in range(6):
                block = raw[:, v, :, 2 + h * 17 : 2 + (h + 1) * 17]
                block[..., 0] = 0.08 - 0.008 * v
                block[..., 1] = 10
                block[..., 2] = 80
                block[..., 3] = 0.8
                block[..., 4] = 0.1
                block[..., 5] = 0.1
                block[..., 6] = 10
                block[..., 7] = 80
                block[..., 8] = 0.8
                block[..., 9] = 0.1
                block[..., 10:17] = 0.08 - 0.008 * v
        path.write_bytes(raw.tobytes())
        self.luts = [
            Sen2CorLUT(
                path,
                band=band,
                resolution=20,
                spacecraft="S2B",
                out=self.device(np.zeros(Sen2CorLUT.table_shape), packed=True),
                stream=int(self.stream.value),
            )
            for band in ("B04", "B12")
        ]
        self.geometry = [self.device([[v]]) for v in (30, 0.5, 5, 90)]
        self.shape = (7, 9)
        self.size = visibility_workspace_bytes(self.shape, 20)
        self.workspace = self.device(
            np.zeros((1, self.size)), dtype=np.uint8, packed=True, upload=False
        )
        self.output = self.device(np.zeros(self.shape))
        self.support = self.device(np.zeros(self.shape), dtype=np.uint8)
        p, t = transfer(40)
        self.swir = np.full(self.shape, p + t * 0.04 / (1 - 0.1 * 0.04), np.float32)

    def run_retrieval(self, red, workspace=None, nir=None):
        sun, height, view, azimuth = self.geometry
        return retrieve_visibility(
            self.device(red),
            self.device(np.full(self.shape, 0.4) if nir is None else nir),
            self.device(self.swir),
            red_lut=self.luts[0],
            swir_lut=self.luts[1],
            solar_zenith_deg=sun,
            elevation_km=height,
            view_zenith_deg=view,
            relative_azimuth_deg=azimuth,
            red_irradiance=1000,
            swir_irradiance=1000,
            initial_km=40,
            pixel_size_m=20,
            out=self.output,
            support=self.support,
            workspace=self.workspace if workspace is None else workspace,
            stream=int(self.stream.value),
        )

    def test_bounded_retrieval_support_and_reflect_smoothing(self):
        known = np.linspace(17.3, 53.8, 63).reshape(self.shape)
        p, t = transfer(known)
        red = (p + t * 0.02 / (1 - 0.1 * 0.02)).astype(np.float32)
        red[0, 0] = np.nan
        red[0, 1] = 0.9
        result = self.run_retrieval(red)
        candidates = np.ones(self.shape, bool)
        candidates[0, :2] = False
        expected = smooth(np.where(candidates, known, known[candidates].mean()), 20)
        expected[0, 0] = np.nan
        np.testing.assert_allclose(
            self.read(result.field), expected, rtol=0, atol=0.06, equal_nan=True
        )
        support = np.ones(self.shape, np.uint8)
        support[0, 0] = 0
        support[0, 1] = 2
        np.testing.assert_array_equal(self.read(result.support), support)
        self.assertTrue(result.provenance["used_ddv"])
        self.assertEqual(result.provenance["valid_pixels"], 62)
        self.assertEqual(result.provenance["bounded_solutions"], 61)

    def test_float32_ndvi_threshold_is_strict(self):
        red = np.full(self.shape, 9, np.float32)
        for value in (np.float32(11), np.nextafter(np.float32(11), np.float32(np.inf))):
            nir = np.full(self.shape, value, np.float32)
            ndvi = (nir - red) / (nir + red)
            expected = int(np.count_nonzero(ndvi > np.float32(0.1)))
            result = self.run_retrieval(red, nir=nir)
            self.assertEqual(result.provenance["ddv_pixels"], expected)
            np.testing.assert_array_equal(self.read(result.field), 40)
            np.testing.assert_array_equal(self.read(result.support), 3)

    def test_insufficient_and_empty_scenes_report_fallback(self):
        result = self.run_retrieval(np.full(self.shape, 0.9))
        np.testing.assert_array_equal(self.read(result.field), 40)
        np.testing.assert_array_equal(self.read(result.support), 3)
        self.assertFalse(result.provenance["used_ddv"])
        self.assertEqual(
            result.provenance["fallback_reason"], "insufficient_bounded_ddv"
        )
        result = self.run_retrieval(np.full(self.shape, np.nan))
        self.assertTrue(np.isnan(self.read(result.field)).all())
        np.testing.assert_array_equal(self.read(result.support), 0)
        self.assertEqual(result.provenance["valid_pixels"], 0)
        self.assertEqual(result.provenance["fallback_reason"], "no_valid_pixels")

    def test_native_ddv_decision_matches_support_at_one_percent(self):
        # The public DDV contract requires at least 1% bounded support.
        self.shape = (3, 67)
        self.size = visibility_workspace_bytes(self.shape, 20)
        self.workspace = self.device(
            np.zeros((1, self.size)), dtype=np.uint8, packed=True, upload=False
        )
        self.output = self.device(np.zeros(self.shape))
        self.support = self.device(np.zeros(self.shape), dtype=np.uint8)
        p, t = transfer(40)
        self.swir = np.full(self.shape, p + t * 0.04 / (1 - 0.1 * 0.04), np.float32)
        bounded_path, bounded_transmission = transfer(23)
        for valid, bounded in ((200, 0), (200, 1), (200, 2), (201, 2), (201, 3)):
            with self.subTest(valid=valid, bounded=bounded):
                red = np.full(self.shape, 0.9, np.float32)
                red.flat[:bounded] = bounded_path + bounded_transmission * 0.02 / (
                    1 - 0.1 * 0.02
                )
                red.flat[valid:] = np.nan
                result = self.run_retrieval(red)
                used = bounded > 0 and 100 * bounded >= valid
                self.assertEqual(result.provenance["valid_pixels"], valid)
                self.assertEqual(result.provenance["bounded_solutions"], bounded)
                self.assertIs(result.provenance["used_ddv"], used)
                self.assertEqual(
                    result.provenance["method"], "ddv" if used else "default_fallback"
                )
                self.assertEqual(
                    result.provenance["fallback_reason"],
                    None if used else "insufficient_bounded_ddv",
                )
                support = np.full(self.shape, 2 if used else 3, np.uint8)
                support.flat[valid:] = 0
                if used:
                    support.flat[:bounded] = 1
                np.testing.assert_array_equal(self.read(result.support), support)
                field = self.read(result.field)
                self.assertTrue(np.isnan(field.flat[valid:]).all())
                np.testing.assert_allclose(
                    field.flat[:valid], 23 if used else 40, rtol=0, atol=0.06
                )

    def test_swir_threshold_compares_float32_reflectance_at_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = (
                np.frombuffer(fixture_bytes(12), dtype=">f4")
                .copy()
                .reshape(12, 8, 8, 104)
            )
            for vis in range(8):
                for height in range(6):
                    block = raw[:, vis, :, 2 + height * 17 : 2 + (height + 1) * 17]
                    block[...] = 0
                    block[..., 1] = block[..., 6] = 100
                    block[..., 3] = block[..., 8] = 1
                    block[3, :, 0] = 0.1 - 0.01 * vis
                    block[3, :, 10:17] = 0.1 - 0.01 * vis
            path = Path(directory) / "identity-swir.atm"
            path.write_bytes(raw.tobytes())
            self.luts = [
                Sen2CorLUT(
                    path,
                    band=band,
                    resolution=20,
                    spacecraft="S2B",
                    out=self.device(np.zeros(Sen2CorLUT.table_shape), packed=True),
                    stream=int(self.stream.value),
                )
                for band in ("B04", "B12")
            ]
        self.geometry = [self.device([[v]]) for v in (0, 0.5, 0, 0)]
        for boundary in (0.01, 0.05, 0.1, 0.12):
            node = np.float32(boundary)
            for value in (
                np.nextafter(node, np.float32(-np.inf)),
                node,
                np.nextafter(node, np.float32(np.inf)),
            ):
                with self.subTest(boundary=boundary, value=value):
                    self.swir = np.full(self.shape, value, np.float32)
                    lower = self.swir > np.float32(0.01)
                    threshold = 0.12
                    for candidate in (0.05, 0.1):
                        if (
                            np.count_nonzero(
                                lower & (self.swir < np.float32(candidate))
                            )
                            >= 0.02 * self.swir.size
                        ):
                            threshold = candidate
                            break
                    count = int(
                        np.count_nonzero(
                            lower & (self.swir.astype(np.float64) < threshold)
                        )
                    )
                    red = 0.5 * float(value) + np.pi * 0.06 * 10 / 1000
                    result = self.run_retrieval(np.full(self.shape, red, np.float32))
                    self.assertEqual(result.provenance["ddv_pixels"], count)
                    self.assertEqual(result.provenance["bounded_solutions"], count)
                    self.assertEqual(result.provenance["upper_threshold"], threshold)
                    used = count > 0
                    self.assertIs(result.provenance["used_ddv"], used)
                    np.testing.assert_array_equal(
                        self.read(result.support), 1 if used else 3
                    )
                    if count == 0:
                        np.testing.assert_array_equal(self.read(result.field), 40)
                        np.testing.assert_array_equal(self.read(result.support), 3)

    def test_short_workspace_and_invalid_pixelsize_fail(self):
        short = self.device(np.zeros((1, self.size - 1)), dtype=np.uint8, packed=True)
        with self.assertRaises(CugeoRasterError) as failure:
            self.run_retrieval(np.full(self.shape, 0.9), workspace=short)
        self.assertEqual(failure.exception.code, 3)
        with self.assertRaises(CugeoRasterError) as failure:
            visibility_workspace_bytes(self.shape, 0)
        self.assertEqual(failure.exception.code, 1)
