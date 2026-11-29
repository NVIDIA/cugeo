# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline alignment completeness and independent-map corruption controls."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import eager_intersects_fixture as fixture
import oracle_manifest
from file_fixture_modes import local_only


class StoredAlignedIntersects(unittest.TestCase):
    def test_modes_use_owned_outputs_without_postgis(self):
        manifest = json.loads((fixture.DIRECTORY / 'manifest.json').read_text())
        answers = json.loads((fixture.DIRECTORY / 'answers.json').read_text())
        captured = json.dumps(dict(reference=manifest['reference'], cases=answers))
        selected = 'selected-container-reference'
        invoked = []
        def reference_process(command, **options):
            self.assertEqual(command[:5], ['uv', 'run', '--no-project', '--python', selected])
            self.assertEqual(command[-1], 'capture')
            self.assertEqual(Path(command[-2]).resolve(), Path(fixture.__file__).resolve())
            invoked.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=captured, stderr='')

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'fixture'
            outputs = [target / name for name in ('answers.json', 'manifest.json')]
            with mock.patch.object(fixture, 'DIRECTORY', target), \
                    mock.patch.object(fixture.subprocess, 'run', side_effect=reference_process):
                with local_only(outputs, directories=[target]), \
                        mock.patch.object(sys, 'argv', ['tool', 'generate', '--python', selected]):
                    fixture.main()
                with local_only(), mock.patch.object(sys, 'argv', ['tool', 'check']):
                    fixture.main()
                self.assertEqual(fixture.load(), answers)
            self.assertTrue(invoked)
            self.assertEqual({p.name for p in target.iterdir()}, {p.name for p in outputs})

    def test_stored_reference_profiles(self):
        self.assertTrue(fixture.load())

    def test_wrong_pair_and_missing_case_fail_after_resealing(self):
        for mutation in ('pair', 'case', 'name-metadata', 'name-marker', 'reference-exception', 'index-join', 'non-json'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                target = Path(directory)
                for name in ('manifest.json', 'answers.json'):
                    shutil.copyfile(fixture.DIRECTORY / name, target / name)
                saved = json.loads((target / 'answers.json').read_text())
                if mutation == 'pair':
                    saved[0]['observations'][0]['outcome']['pairs'][0][0] = 1
                elif mutation == 'case':
                    saved.pop()
                else:
                    case = next(c for c in saved if c['name'] == 'ordered-subset-distinct-nan')
                    observation = case['observations'][0]
                    if mutation == 'name-metadata':
                        observation['outcome'].pop('index_name_identity')
                    elif mutation == 'name-marker':
                        observation['outcome']['index_name'] = {'nan': 'unknown'}
                    elif mutation == 'reference-exception':
                        observation['reference_outcome']['error'] = 'ValueError'
                    elif mutation == 'index-join':
                        observation['reference_outcome'].pop('index_join')
                    else:
                        observation['outcome']['index_name'] = float('nan')
                (target / 'answers.json').write_text(json.dumps(saved))
                manifest = json.loads((target / 'manifest.json').read_text())
                (target / 'manifest.json').write_bytes(oracle_manifest.seal(target, manifest))
                with self.assertRaises(ValueError):
                    fixture.load(target)

    def test_invalid_captures_write_nothing(self):
        manifest = json.loads((fixture.DIRECTORY / 'manifest.json').read_text())
        for mutation in ('case', 'pair', 'name-metadata', 'non-json'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                saved = json.loads((fixture.DIRECTORY / 'answers.json').read_text())
                if mutation == 'case':
                    saved.pop()
                else:
                    profile = next(case for case in saved if case['name'] == 'ordered-subset-numeric-names')
                    outcome = profile['observations'][0]['outcome']
                    if mutation == 'pair':
                        outcome['pairs'][0][0] = 1
                    elif mutation == 'name-metadata':
                        outcome.pop('index_name_identity')
                    else:
                        outcome['index_name'] = float('nan')
                target = Path(directory) / 'fixture'
                captured = json.dumps(dict(reference=manifest['reference'], cases=saved))
                response = subprocess.CompletedProcess([], 0, stdout=captured, stderr='')
                with mock.patch.object(fixture, 'DIRECTORY', target), \
                        mock.patch.object(fixture.subprocess, 'run', return_value=response), \
                        mock.patch.object(sys, 'argv', ['tool', 'generate', '--python', 'selected-container-reference']):
                    with self.assertRaises(ValueError):
                        fixture.main()
                self.assertFalse(target.exists())
