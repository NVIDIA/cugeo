# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier sealed callable profiles and fail-closed controls; no live reference evaluator."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'tools'))
from geometry_maps.distance_arguments import load, PATH
import oracle_manifest


class StoredDistanceArguments(unittest.TestCase):
    def test_complete_offline_capture(self):
        with mock.patch('geopandas.GeoSeries.dwithin', side_effect=AssertionError('live oracle')):
            self.assertTrue(load()['cases'])
        count, problems = oracle_manifest.verify(paths=['tests/fixtures/eager-distance-arguments.json'])
        self.assertGreater(count, 0)
        self.assertEqual(problems, [])

    def test_missing_and_incomplete_capture_fail(self):
        record = load()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'capture.json'
            with self.assertRaises(FileNotFoundError):
                load(path)
            for collection in ('cases', 'buffer_cases'):
                incomplete = copy.deepcopy(record)
                incomplete[collection].pop()
                path.write_bytes(oracle_manifest.encode(incomplete))
                with self.assertRaises(ValueError):
                    load(path)
