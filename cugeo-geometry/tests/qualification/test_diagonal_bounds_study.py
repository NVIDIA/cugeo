# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier rational-oracle checks of the host diagonal-bound study."""

from fractions import Fraction
import itertools
import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import diagonal_bounds_study as study


class BoundsTests(unittest.TestCase):
    def assert_contains(self, points):
        result = study.bounds(points)
        for i, sign in enumerate((1, -1)):
            exact = [Fraction(x) + sign * Fraction(y) for x, y in points]
            for envelope in (result.diagonal64, result.diagonal32):
                lo, hi = envelope[2 * i:2 * i + 2]
                self.assertLessEqual(lo, min(exact))
                self.assertGreaterEqual(hi, max(exact))

    def test_exact_rational_enclosure_full_finite_range(self):
        values = (0.0, -0.0, 2.0 ** -1074, -(2.0 ** -1074), 1.0, -1.0,
                  math.nextafter(1.0, math.inf), 2.0 ** -53, -2.0 ** -53,
                  study.FLOAT_MAX, -study.FLOAT_MAX, sys.float_info.max, -sys.float_info.max)
        for point in itertools.product(values, repeat=2):
            with self.subTest(point=point):
                self.assert_contains([point])
        rng = random.Random(417)
        for _ in range(100):
            points = []
            while len(points) < 8:
                pair = tuple(struct.unpack("=d", struct.pack("=Q", rng.getrandbits(64)))[0]
                             for _ in range(2))
                if all(math.isfinite(v) for v in pair):
                    points.append(pair)
            self.assert_contains(points)

    def test_sum_rounding_precedes_float_storage_rounding(self):
        b = study.bounds([(1.0, 2.0 ** -53)])
        exact = Fraction(1) + Fraction(1, 2 ** 53)
        self.assertLess(1.0, exact)
        self.assertGreaterEqual(b.diagonal64[1], exact)
        self.assertGreater(b.diagonal32[1], b.diagonal64[1])

    def test_touching_duplicate_and_degenerate_pairs_are_not_rejected(self):
        self.assertFalse(study.separated((0, 1, 0, 1), (1, 2, 1, 2)))
        self.assertFalse(study.separated((1, 2, 1, 2), (0, 1, 0, 1)))
        pairs = [([(0, 0), (2, 2)], [(2, 2), (3, 0)]),
                 ([(1, 1), (1, 1)], [(1, 1)]),
                 ([(0.1, 0.2), (3.4, 5.6)], [(0.1, 0.2), (3.4, 5.6)])]
        for a, b in pairs:
            left, right = study.bounds(a), study.bounds(b)
            self.assertFalse(study.separated(left.diagonal64, right.diagonal64))
            self.assertFalse(study.separated(left.diagonal32, right.diagonal32))

    def test_diagonal_separates_disjoint_lines_with_overlapping_boxes(self):
        a = study.bounds([(0, 0), (2, 2)])
        b = study.bounds([(0, 1), (1, 2)])
        self.assertTrue(study.separated(a.diagonal64, b.diagonal64))
        self.assertTrue(study.separated(a.diagonal32, b.diagonal32))

    def test_empty_and_nonfinite_input(self):
        self.assertIsNone(study.bounds([]))
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                study.bounds([(value, 0)])

    def test_axis_box_saturation_matches_prepared_tree_contract(self):
        b = study.bounds([(sys.float_info.max, -sys.float_info.max)])
        self.assertEqual(b.box, (study.FLOAT_MAX, study.FLOAT_MAX,
                                 -study.FLOAT_MAX, -study.FLOAT_MAX))

    def test_ordinary_axis_rounding_is_directed(self):
        down, up = float.fromhex("0x1.999998p-4"), float.fromhex("0x1.99999ap-4")
        for value, low, high in ((0.1, down, up), (-0.1, -up, -down)):
            self.assertEqual(study.bounds([(value, value)]).box, (low, high, low, high))

class EvidenceTests(unittest.TestCase):
    def test_complete_replay_partition_and_corrupted_oracle(self):
        intervals = {0: study.bounds([(0, 0), (2, 2)]),
                     1: study.bounds([(0, 1), (1, 2)]),
                     2: study.bounds([(0, 0), (2, 2)])}
        oracle = {(0, 1): 0, (0, 2): 1}
        rows = [dict(left=0, right=1, intersects=0, replay=0,
                     replay_ray_edges=7, replay_segment_tests=2),
                dict(left=0, right=2, intersects=1, replay=1,
                     replay_ray_edges=3, replay_segment_tests=0)]
        totals = study.replay_summary(oracle, intervals, rows)
        self.assertEqual((totals["pairs"], totals["ray_edges"], totals["segment_tests"]), (2, 10, 2))
        self.assertEqual((totals["rejected32_ray_edges"], totals["rejected32_segment_tests"]), (7, 2))
        for wrong in ([], rows[:1], rows + rows[:1],
                      [rows[0] | {"right": 8}, rows[1]],
                      [rows[0] | {"replay": -1}, rows[1]],
                      [rows[0] | {"replay_ray_edges": -1}, rows[1]]):
            with self.subTest(rows=wrong), self.assertRaises(ValueError):
                study.replay_summary(oracle, intervals, wrong)
        with self.assertRaises(ValueError):
            study.replay_summary(oracle | {(0, 1): 1}, intervals, rows)


if __name__ == "__main__":
    unittest.main()
