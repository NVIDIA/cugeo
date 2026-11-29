# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline integrity of the radius model and preserved native evidence."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import oracle_manifest
import spheroid_radius_fixture as fixture


class SpheroidRadiusFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name) / 'radius'
        shutil.copytree(fixture.DIRECTORY, directory)
        self.directory = directory
        patched = patch.object(fixture, 'DIRECTORY', directory)
        patched.start()
        self.addCleanup(patched.stop)

    def reseal(self):
        path = self.directory / 'manifest.json'
        manifest = json.loads(path.read_bytes())
        path.write_bytes(oracle_manifest.seal(self.directory, manifest))

    def test_frozen_model_and_native_evidence_pass(self):
        self.assertGreater(fixture.check(), 0)

    def test_resealed_native_values_are_bound_to_capture(self):
        path = self.directory / 'native-observation.json'
        original = path.read_bytes()
        for key, value in (('within', False), ('distance', 0.), ('radius', 15951.)):
            with self.subTest(key=key):
                observation = json.loads(original)
                observation[key] = value
                path.write_text(json.dumps(observation) + '\n')
                self.reseal()
                with self.assertRaises(ValueError):
                    fixture.check()
        path.write_bytes(original)

    def test_capture_and_native_provenance_fail_closed(self):
        for name in ('capture.sql', 'native-capture-manifest.json'):
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                if name.endswith('.sql'):
                    path.write_bytes(original + b'\n')
                else:
                    provenance = json.loads(original)
                    provenance['reference']['artifacts'] = {}
                    path.write_text(json.dumps(provenance))
                self.reseal()
                with self.assertRaises(ValueError):
                    fixture.check()
                path.write_bytes(original)

    def test_changed_generated_expectation_is_refused(self):
        path = self.directory / 'cases.hpp'
        path.write_bytes(path.read_bytes() + b'\n')
        self.reseal()
        with self.assertRaises(ValueError):
            fixture.check()

    def test_missing_case_is_refused(self):
        path = self.directory / 'expectations.json'
        recorded = json.loads(path.read_bytes())
        recorded['cases'].pop()
        path.write_text(json.dumps(recorded))
        self.reseal()
        with self.assertRaises(ValueError):
            fixture.check()


if __name__ == '__main__':
    unittest.main()
