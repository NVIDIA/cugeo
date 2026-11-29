# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline eager type/count fixture integrity and pre-commit scope."""

import builtins
import contextlib
import copy
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import eager_geometry_info_fixture as fixture
import oracle_manifest
import pre_commit
import pre_commit_selection as selection


class EagerGeometryInfoFixtureTests(unittest.TestCase):
    def setUp(self):
        self.expected = fixture.load()
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(temporary)
        self.source = root / fixture.SOURCE
        self.source.mkdir(parents=True)
        for name in ('manifest.json', 'shapes.parquet', 'measures.tsv'):
            shutil.copyfile(ROOT / fixture.SOURCE / name, self.source / name)
        self.manifest_path = self.source / 'manifest.json'
        self.manifest = json.loads(self.manifest_path.read_text())
        self.enterContext(mock.patch.object(fixture, 'ROOT', root))
        self.enterContext(mock.patch.object(oracle_manifest, 'ROOT', root))

    def write_manifest(self, manifest):
        self.manifest_path.write_bytes(oracle_manifest.encode(manifest))

    def test_check_entrypoint_is_offline_and_preserves_answers(self):
        original_import = builtins.__import__
        def offline(name, *args, **kwargs):
            if name.split('.')[0] in ('geopandas', 'shapely', 'psycopg', 'psycopg2'):
                raise AssertionError(f'check imported a live reference: {name}')
            return original_import(name, *args, **kwargs)
        answers = (fixture.DIRECTORY / 'answers.json').read_bytes()
        with mock.patch('builtins.__import__', side_effect=offline), \
                mock.patch('subprocess.run', side_effect=AssertionError('check launched a process')), \
                mock.patch.object(sys, 'argv', ['eager_geometry_info_fixture.py', 'check']), \
                contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(ROOT / 'tools/eager_geometry_info_fixture.py'), run_name='__main__')
            self.assertEqual(fixture.load(), self.expected)
        self.assertEqual((fixture.DIRECTORY / 'answers.json').read_bytes(), answers)

    def test_unrelated_manifest_metadata_and_case_do_not_invalidate_answers(self):
        for change in ('metadata', 'case'):
            with self.subTest(change=change):
                manifest = copy.deepcopy(self.manifest)
                if change == 'metadata':
                    manifest['unrelated_metadata'] = {'description': 'another operation'}
                else:
                    manifest['cases'].append({'name': 'unrelated-geometry-case'})
                    (self.source / 'unrelated.tsv').write_text('unrelated\n')
                    manifest['sha256']['unrelated.tsv'] = oracle_manifest.digest(b'unrelated\n')
                self.write_manifest(manifest)
                self.assertEqual(fixture.load(), self.expected)

    def test_each_consumed_input_is_sealed_even_when_source_manifest_is_updated(self):
        for name in ('shapes.parquet', 'measures.tsv'):
            path = self.source / name
            original = path.read_bytes()
            with self.subTest(input=name):
                changed = original + b'\n'
                path.write_bytes(changed)
                manifest = copy.deepcopy(self.manifest)
                manifest['sha256'][name] = oracle_manifest.digest(changed)
                self.write_manifest(manifest)
                with self.assertRaises(oracle_manifest.StoredOracleError):
                    fixture.load()
            path.write_bytes(original)
            self.write_manifest(self.manifest)

    def test_source_reference_identity_and_consumed_hashes_are_checked(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['reference']['postgis'] = '0.0.0'
        self.write_manifest(manifest)
        with self.assertRaises(oracle_manifest.StoredOracleError):
            fixture.load()
        for name in ('shapes.parquet', 'measures.tsv'):
            with self.subTest(input=name):
                manifest = copy.deepcopy(self.manifest)
                manifest['sha256'][name] = '0' * 64
                self.write_manifest(manifest)
                with self.assertRaises(ValueError):
                    fixture.load()

    def test_precommit_selects_fixture_consumed_inputs_and_pin_only(self):
        selection.assert_fixture_check(self, 'eager-geometry-info',
            'tools/eager_geometry_info_fixture.py', 'tests/fixtures/eager-geometry-info/', shared_inputs=False)
        selection.assert_selects(self, 'eager-geometry-info', [
            f'{fixture.SOURCE}/shapes.parquet', f'{fixture.SOURCE}/measures.tsv',
            'tests/fixtures/reference-environment.json'])
        check = selection.check('eager-geometry-info')
        for path in (f'{fixture.SOURCE}/manifest.json', f'{fixture.SOURCE}/unrelated.tsv',
                     'tools/eager_set_crs_fixture.py', 'python/cugeo/geometry/_eager.py'):
            with self.subTest(unrelated=path):
                self.assertEqual(pre_commit.select_checks([check], [path]), [])
