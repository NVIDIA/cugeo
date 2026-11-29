# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from affine import Affine

import cugeo.raster
import cugeo.raster.cuda as cuda


class TestSampleMinimumSurface(unittest.TestCase):
    def test_public_surface_and_closed_spec_validation(self):
        self.assertIn("sample_minimum_cuda", cugeo.raster.diagnostics.capabilities())
        for name in (
            "SampleMinimumExecution",
            "SampleMinimumPrepared",
            "SampleMinimumReceipt",
            "SampleMinimumSpec",
        ):
            self.assertIn(name, cuda.__all__)
            self.assertIsNotNone(getattr(cuda, name))
        identity = Affine.identity()
        spec = cuda.SampleMinimumSpec(32, 16, (identity,) * 4)
        self.assertEqual((spec.width, spec.height), (32, 16))
        self.assertIs(spec.resampling, cugeo.raster.enums.Resampling.nearest)
        with self.assertRaisesRegex(ValueError, "exactly four"):
            cuda.SampleMinimumSpec(1, 1, (identity,) * 3)
        with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
            cuda.SampleMinimumSpec(1, 1, (identity,) * 4, resampling=cugeo.raster.enums.Resampling.cubic)
        self.assertEqual(caught.exception.code, 2)
        nonfinite = list(identity.to_gdal())
        nonfinite[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            cuda.SampleMinimumSpec(1, 1, (Affine.from_gdal(*nonfinite),) * 4)


if __name__ == "__main__":
    unittest.main()
