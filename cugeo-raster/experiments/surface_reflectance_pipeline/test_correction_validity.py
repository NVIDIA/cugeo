# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU controls for the analytic correction-validity oracle only."""

import unittest

import numpy as np
from check_correction_validity import expected_plane


class CorrectionOracleTests(unittest.TestCase):
    def test_status_precedence_missing_bits_nonfinite_and_finite_range(self):
        toa = np.array([[0, -.125, 1.5, .5, np.nan, np.inf, -np.inf, .25, .25]], np.float32)
        status = np.array([[0, 0, 0, 3, 0, 4, 0, 0, 0]], np.uint8)
        bitmap = np.array([127, 255], np.uint8)
        domain = np.array([[True]*8 + [False]])
        surface, codes, bits, encoded = expected_plane(toa, status, bitmap, domain)
        np.testing.assert_array_equal(surface, [[0, -.125, 1.5, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]])
        np.testing.assert_array_equal(codes, [[0, 0, 0, 3, 2, 4, 2, 2, 2]])
        np.testing.assert_array_equal(np.unpackbits(bits, bitorder="little")[:9], [1, 1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(encoded, [[1000, 1, 16000, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(surface.dtype, np.dtype(np.float32))
        self.assertEqual(codes.dtype, np.dtype(np.uint8))
        self.assertEqual(encoded.dtype, np.dtype(np.uint16))
        np.testing.assert_array_equal(status, [[0, 0, 0, 3, 0, 4, 0, 0, 0]])
        np.testing.assert_array_equal(bitmap, [127, 255])

    def test_each_prior_failure_wins_over_missing_correction(self):
        toa = np.full((1, 5), np.nan, np.float32)
        status = np.array([[1, 2, 3, 4, 5]], np.uint8)
        surface, codes, bits, encoded = expected_plane(toa, status, np.array([255], np.uint8),
                                                      np.zeros((1, 5), bool))
        self.assertTrue(np.isnan(surface).all())
        np.testing.assert_array_equal(codes, [[1, 2, 3, 4, 5]])
        np.testing.assert_array_equal(np.unpackbits(bits, bitorder="little")[:5], [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(encoded, np.zeros((1, 5), np.uint16))


if __name__ == "__main__":
    unittest.main()
