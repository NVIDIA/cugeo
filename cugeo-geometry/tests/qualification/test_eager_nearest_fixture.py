# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline nearest captures and controls through the production test comparators."""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'tools'))
from geometry_maps import nearest as oracle
import oracle_manifest


class StoredEagerNearest(unittest.TestCase):
    def test_manifest_and_complete_stored_rows(self):
        containers, cases, metrics = oracle.captures()
        count, problems = oracle_manifest.verify(paths=['tests/fixtures/eager-nearest/manifest.json'])
        self.assertGreater(count, 0)
        self.assertEqual(problems, [])
        for case in containers['matrix']:
            actual = oracle.snapshot(oracle.frame(case['output']))
            oracle.compare_full(actual, case['output'])
            if actual['rows']:
                wrong = copy.deepcopy(actual)
                wrong['rows'][0][0] = -1
                with self.assertRaises(AssertionError):
                    oracle.compare_full(wrong, case['output'])
                wrong = dict(actual, rows=actual['rows'][1:], index=actual['index'][1:])
                with self.assertRaises(AssertionError):
                    oracle.compare_full(wrong, case['output'])

    def test_exact_native_ties_reference_band_and_wrong_status_controls(self):
        _, cases, metrics = oracle.captures()
        for case in cases:
            for cutoff in [None, *(float.fromhex(v) for v in case['radii'])]:
                pairs = oracle.native_expected(case, metrics[case['name']], cutoff)
                for how in ('inner', 'left'):
                    with self.subTest(case=case['name'], cutoff=cutoff, how=how):
                        if pairs is None:
                            for wrong in ([], [(q, None, None) for q in range(len(case['q']))]):
                                with self.assertRaises(AssertionError):
                                    oracle.compare_native(case, metrics[case['name']], wrong, cutoff, how)
                            continue
                        observed = pairs if how == 'inner' else [p for q in range(len(case['q']))
                            for p in ([p for p in pairs if p[0] == q] or [(q, None, None)])]
                        oracle.compare_native(case, metrics[case['name']], observed, cutoff, how)
                        if observed:
                            for wrong in (observed[1:], observed + [observed[0]]):
                                with self.assertRaises(AssertionError):
                                    oracle.compare_native(case, metrics[case['name']], wrong, cutoff, how)
                        if case['name'] in ('rot_pr_1', 'rot_pr_5') and cutoff is None:
                            q, t, distance = next((i, t, float.fromhex(d)) for i, t, valid, d in metrics[case['name']]['pairs']
                                                 if valid and (i, t) not in {(i, t) for i, t, _ in pairs})
                            with self.assertRaises(AssertionError):
                                oracle.compare_native(case, metrics[case['name']], observed + [(q, t, distance)], cutoff, how)
                            far = next(p for p in case['reference_distances'] if p['t'] == len(case['t'])-1)
                            with self.assertRaises(AssertionError):
                                oracle.compare_native(case, metrics[case['name']], observed + [(0, far['t'], float.fromhex(far['distance']))], cutoff, how)
