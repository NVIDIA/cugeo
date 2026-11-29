# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline distance provenance, completeness and corruption controls."""
import json
from pathlib import Path
import shutil
import sys
import subprocess
from unittest import mock
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import eager_distance_fixture as fixture
import oracle_manifest
from file_fixture_modes import local_only


class StoredAlignedDistance(unittest.TestCase):
    def test_modes_import_only_sealed_postgis(self):
        manifest = json.loads((fixture.DIRECTORY / 'manifest.json').read_text())
        saved = fixture.load()
        captured = dict(reference=manifest['container_reference'], geometry=saved['geometry'], cases=saved['containers'])
        selected = 'selected-container-reference'
        def reference_process(command, **options):
            self.assertEqual(command[:5], ['uv', 'run', '--no-project', '--python', selected])
            self.assertEqual(command[-3], 'capture')
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(captured), stderr='')
        source = fixture.DIRECTORY
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'fixture'
            outputs = [target / p.name for p in source.iterdir()]
            with mock.patch.object(fixture, 'DIRECTORY', target), \
                    mock.patch.object(fixture.subprocess, 'run', side_effect=reference_process):
                with local_only(outputs, directories=[target]), \
                        mock.patch.object(sys, 'argv', ['tool', 'generate', '--sealed', str(source), '--python', selected]):
                    fixture.main()
                with local_only(), mock.patch.object(sys, 'argv', ['tool', 'check']):
                    fixture.main()

    def test_stored_postgis_and_container_profiles(self):
        self.assertTrue(fixture.load()['rows'])

    def test_pair_missing_case_and_value_corruption_fail(self):
        for mutation in ('pair', 'case', 'value'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                target = Path(directory)
                for source in fixture.DIRECTORY.iterdir():
                    shutil.copyfile(source, target / source.name)
                path = target / 'containers.json'
                saved = json.loads(path.read_text())
                if mutation == 'pair':
                    saved[0]['outcome']['pairs'][0][0] = 1
                elif mutation == 'case':
                    saved.pop()
                else:
                    saved[0]['outcome']['values'][0] += .25
                path.write_text(json.dumps(saved))
                manifest = json.loads((target / 'manifest.json').read_text())
                (target / 'manifest.json').write_bytes(oracle_manifest.seal(target, manifest))
                with self.assertRaises(ValueError):
                    fixture.load(target)

    def test_resealed_swapped_inputs_and_wkb_fail(self):
        for mutation in ('inputs', 'geometry'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                target = Path(directory)
                for source in fixture.DIRECTORY.iterdir():
                    shutil.copyfile(source, target / source.name)
                for name in (('inputs.json', 'geometry.json') if mutation == 'inputs' else ('geometry.json',)):
                    data = json.loads((target / name).read_text())
                    left = data['point_point']['left']
                    left[0], left[1] = left[1], left[0]
                    (target / name).write_text(json.dumps(data))
                receipt = json.loads((target / 'receipt.json').read_text())
                receipt['sha256']['inputs.json'] = oracle_manifest.digest((target / 'inputs.json').read_bytes())
                (target / 'receipt.json').write_text(json.dumps(receipt))
                manifest = json.loads((target / 'manifest.json').read_text())
                (target / 'manifest.json').write_bytes(oracle_manifest.seal(target, manifest))
                oracle_manifest.check(target, json.loads((target / 'manifest.json').read_text()))
                reason = 'SQL input occurrences' if mutation == 'inputs' else 'consumed WKB'
                with self.assertRaisesRegex(ValueError, reason):
                    fixture.load(target)
