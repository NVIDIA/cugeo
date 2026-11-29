# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand direct-row oracle controls against generated affine input fields."""

import unittest

import numpy as np
from prepared_table_oracle import sample_raw
from python_tests.test_surface_reflectance_lut import fixture_bytes


class RawOracleTests(unittest.TestCase):
    def test_independent_affine_expectations_endpoints_and_height_extension(self):
        points = np.array(
            [[13, 25, 3.25, 7, 75], [120, 70, 100, 10, 180], [5, 0, 0, 0, 0]]
        )
        for resolution, bands, slot in ((10, 4, 2), (20, 12, 3), (60, 12, 3)):
            v = np.interp(points[:, 0], [5, 7, 10, 15, 23, 40, 80, 120], np.arange(8))
            z, h, w, a = (
                points[:, 1] / 10,
                np.minimum(points[:, 2], 3.5) * 2,
                points[:, 3] / 10,
                points[:, 4] / 30,
            )
            expected = np.array(
                [
                    (
                        0.01
                        + 0.003 * v
                        + 0.001 * z
                        + 0.002 * h
                        + 0.0005 * slot
                        + w * (0.001 + 0.0001 * a)
                    )
                    * 10,
                    (5 + 0.2 * v + 0.3 * z + 0.4 * h + w * 0.01) * 10,
                    (80 + v + z + h + w * 0.01) * 10,
                    0.7 + 0.002 * v + w * 0.01,
                    0.1 + 0.001 * z + w * 0.01,
                    0.12 + 0.001 * h,
                ]
            ).T
            actual = sample_raw(
                fixture_bytes(bands),
                band="B04",
                resolution=resolution,
                coordinates=points,
            )
            np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-7)

    def test_nan_and_each_invalid_domain(self):
        points = np.tile([40.0, 30, 0, 5, 90], (8, 1))
        for i, (axis, value) in enumerate(
            (
                (0, 4),
                (0, 121),
                (1, -1),
                (1, 71),
                (2, -0.1),
                (3, 11),
                (4, 181),
                (2, np.nan),
            )
        ):
            points[i, axis] = value
        result = sample_raw(
            fixture_bytes(), band="B04", resolution=10, coordinates=points
        )
        self.assertEqual(result.shape, (len(points), 6))
        self.assertTrue(np.isnan(result).all())

    def test_changed_raw_input_has_independently_changed_answer(self):
        raw = np.frombuffer(fixture_bytes(), dtype=">f4").copy().reshape(4, 8, 8, 104)
        raw[2, :, :, 2] += np.float32(0.1)
        actual = sample_raw(
            raw.tobytes(), band="B04", resolution=10, coordinates=[[5, 0, 0, 0, 0]]
        )
        np.testing.assert_allclose(actual[0, 0], 1.11, rtol=2e-7)


if __name__ == "__main__":
    unittest.main()
