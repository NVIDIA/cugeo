# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier benchmark caller and evidence contracts against input addresses."""

import hashlib
import unittest

import numpy as np

from benchmarks.benchmark_layout_copy import make_source, run_direction


def physical_hash(array):
    offsets = []
    for index in np.ndindex(array.shape):
        offset = sum(i * stride for i, stride in zip(index, array.strides))
        offsets.append((offset, array[index].tobytes()))
    return hashlib.sha256(b''.join(value for _, value in sorted(offsets))).hexdigest()


class BenchmarkArrayContractTests(unittest.TestCase):
    def test_layout_evidence_hashes_follow_address_order(self):
        for direction in ('bip-to-bsq', 'bsq-to-bip'):
            with self.subTest(direction=direction):
                source = make_source(direction.split('-to-')[0], 4, 5, 3, np.dtype('uint16'), 7)
                packet = run_direction(direction, height=4, width=5, bands=3,
                    dtype=np.dtype('uint16'), seed=7, warmup=0, iterations=1,
                    allocation_mode='reuse', prepared_workers=0)
                facts = packet['correctness']
                self.assertEqual(facts['source_physical_sha256'], physical_hash(source))
                target = (np.ascontiguousarray(source) if direction == 'bip-to-bsq'
                    else np.ascontiguousarray(source.transpose(1, 2, 0)).transpose(2, 0, 1))
                self.assertEqual(facts['reference_physical_sha256'], physical_hash(target))
                self.assertEqual(facts['output_physical_sha256'], physical_hash(target))
                logical = hashlib.sha256(np.ascontiguousarray(source.transpose(1, 2, 0)).tobytes()).hexdigest()
                self.assertEqual(facts['output_logical_hwb_sha256'], logical)
                self.assertEqual(facts['reference_logical_hwb_sha256'], logical)

