# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand device calibration/correction/warp/encoding integration."""

from __future__ import annotations

from affine import Affine

import numpy as np

from cugeo.raster import CugeoRasterError, _core
from cugeo.raster.enums import Resampling
from cugeo.raster.extensions.sentinel2.surface_reflectance import (
    BandCalibration,
    encode_l2a,
    l1b_to_reflectance,
    toa_to_surface,
)
from python_tests.test_surface_reflectance import _SurfaceReflectanceDeviceCase


class SurfacePipelineCudaTests(_SurfaceReflectanceDeviceCase):
    def test_l1b_calibration_special_values_quality_and_illumination(self):
        dn = np.array(
            [[0, 65535, 99, 100, 101, 200], [300, 400, 500, 600, 700, 800]], np.uint16
        )
        illumination = np.array([[1, 1, 1, 1, 0.5, -1]], np.float32)
        valid = np.ones(dn.shape, np.uint8)
        valid[1, 2] = 0
        output = self.device(np.zeros(dn.shape))
        calibration = BandCalibration(
            "B04", 2, -100, 1000, 0, 65535, "analytic calibration"
        )
        l1b_to_reflectance(
            self.device(dn, dtype=np.uint16),
            calibration,
            self.device(illumination),
            validity=self.device(valid, dtype=np.uint8),
            out=output,
            stream=int(self.stream.value),
        )
        expected = (dn.astype(np.float64) - 100) * np.pi / (2000 * illumination)
        mask = (dn == 0) | (dn == 65535) | (valid == 0) | (illumination <= 0)
        expected = np.where(mask, np.nan, expected)
        np.testing.assert_allclose(
            self.read(output), expected, rtol=3e-6, atol=2e-7, equal_nan=True
        )
        bad = BandCalibration("B04", 0, -100, 1000, 0, 65535, "invalid gain")
        with self.assertRaises(CugeoRasterError) as failure:
            l1b_to_reflectance(
                self.device(dn, dtype=np.uint16),
                bad,
                self.device(illumination),
                validity=self.device(valid, dtype=np.uint8),
                out=output,
                stream=int(self.stream.value),
            )
        self.assertEqual(failure.exception.code, 1)

    def test_correct_then_warp_then_quantize_on_one_stream(self):
        dn = np.arange(12, dtype=np.uint16).reshape(2, 6) * 100 + 200
        toa = self.device(np.zeros(dn.shape))
        surface = self.device(np.zeros(dn.shape))
        calibration = BandCalibration(
            "B04", 2, -100, 1000, 0, 65535, "analytic calibration"
        )
        l1b_to_reflectance(
            self.device(dn, dtype=np.uint16),
            calibration,
            self.device([[1]]),
            validity=self.device([[1]], dtype=np.uint8),
            out=toa,
            stream=int(self.stream.value),
        )
        coefficients = self.coefficients(
            self.device([[0.01]]), self.device([[0.8]]), self.device([[0.1]])
        )
        toa_to_surface(toa, coefficients, out=surface, stream=int(self.stream.value))
        warped = self.device(np.zeros(dn.shape))
        status = self.device(np.zeros((1, dn.size)), dtype=np.uint8, packed=True)
        status.interface["strides"] = None
        status.interface["shape"] = (dn.size,)
        plan = _core.AffineWarp(
            dn.shape,
            dn.shape,
            np.float32,
            Affine.from_gdal(*(0.5, 1, 0, 0, 0, 1)),
            resampling=Resampling.bilinear,
            source_nodata=np.nan,
            output_fill=np.nan,
        )
        self.addCleanup(plan.close)
        prepared = plan.prepare_cuda(context=self.runtime.context)
        self.addCleanup(prepared.close)
        with prepared.enqueue(
            surface, warped, status, stream=int(self.stream.value)
        ) as execution:
            execution.wait()
        output = self.device(np.zeros(dn.shape), dtype=np.uint16)
        encode_l2a(warped, out=output, stream=int(self.stream.value))
        physical = (dn.astype(np.float64) - 100) * np.pi / 2000
        delta = physical - 0.01
        correction = delta / (0.8 + 0.1 * delta)
        expected = np.zeros(dn.shape, np.uint16)
        expected[:, :-1] = np.clip(
            np.rint((correction[:, :-1] + correction[:, 1:]) * 0.5 * 10000 + 1000),
            1,
            65535,
        ).astype(np.uint16)
        np.testing.assert_array_equal(self.read(output), expected)
