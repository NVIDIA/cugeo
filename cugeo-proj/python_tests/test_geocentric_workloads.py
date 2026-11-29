# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import pyproj

from tools.geocentric_workloads import (
    TOLERANCE_METRES,
    geographic_corpus,
    maximum_ecef_error,
    model_forward,
    model_inverse,
)


class GeocentricWorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forward_oracle = pyproj.Transformer.from_crs(
            "EPSG:4979", "EPSG:4978", always_xy=True
        )

    def test_forward_cuda_model_matches_proj_on_hard_and_random_rows(self):
        longitude, latitude, height = geographic_corpus(np, random_rows=100_000)
        actual = model_forward(np, longitude, latitude, height)
        expected = self.forward_oracle.transform(longitude, latitude, height)
        self.assertLessEqual(
            maximum_ecef_error(np, actual, expected), TOLERANCE_METRES
        )

    def test_refined_inverse_reconstructs_original_ecef_within_one_micrometre(self):
        longitude, latitude, height = geographic_corpus(np, random_rows=100_000)
        expected_ecef = self.forward_oracle.transform(longitude, latitude, height)
        inverse = model_inverse(np, *expected_ecef)
        reconstructed = self.forward_oracle.transform(*inverse)
        self.assertLessEqual(
            maximum_ecef_error(np, reconstructed, expected_ecef),
            TOLERANCE_METRES,
        )


if __name__ == "__main__":
    unittest.main()
