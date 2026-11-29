# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The native parity fixture is the exact representation of the stored capture."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock


PARITY = Path(__file__).resolve().parent / 'parity'


def load_renderer(directory):
    # The manifest seals every file of the fixture directory, so the import
    # writes no bytecode cache beside render.py.
    spec = importlib.util.spec_from_file_location('error_parity_render', directory / 'render.py')
    renderer = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, 'dont_write_bytecode', True):
        spec.loader.exec_module(renderer)
    return renderer


def copy_fixture(target):
    shutil.copytree(PARITY, target, ignore=shutil.ignore_patterns('__pycache__'))


class NativeStoredParity(unittest.TestCase):
    def renderer(self):
        return load_renderer(PARITY)

    def test_loading_the_renderer_leaves_its_fixture_sealed(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(sys, 'dont_write_bytecode', False):
            fixture = Path(directory) / 'parity'
            copy_fixture(fixture)
            for _ in range(2):
                renderer = load_renderer(fixture)
                with mock.patch.object(sys, 'argv', ['render.py', '--check']):
                    self.assertEqual(renderer.main(), 0)

    def test_native_header_matches_stored_inputs_and_answers(self):
        renderer = self.renderer()
        self.assertEqual(renderer.render(), (renderer.HERE / 'oracle.inc').read_bytes())

    def test_writer_retains_exact_capture_and_environment_binding(self):
        renderer = self.renderer()
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / 'parity'
            copy_fixture(fixture)
            manifest = (fixture / 'manifest.json').read_bytes()
            header = (fixture / 'oracle.inc').read_bytes()
            with mock.patch.object(renderer, 'HERE', fixture), mock.patch.object(sys, 'argv', ['render.py']):
                self.assertEqual(renderer.main(), 0)
            self.assertEqual((fixture / 'manifest.json').read_bytes(), manifest)
            self.assertEqual((fixture / 'oracle.inc').read_bytes(), header)

    def test_writer_regenerates_artifacts_and_reseals_unrelated_native_input_changes(self):
        renderer = self.renderer()
        with tempfile.TemporaryDirectory() as directory:
            copy_root = Path(directory)
            fixture = copy_root / 'parity'
            copy_fixture(fixture)
            for name in (renderer.NATIVE_INPUT, renderer.CAPTURE_ENVIRONMENT):
                copied = copy_root / name
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(renderer.oracle_manifest.ROOT / name, copied)
            native = copy_root / renderer.NATIVE_INPUT
            native.write_bytes(native.read_bytes() + b'// Unrelated oracle case.\n')
            manifest_file = fixture / 'manifest.json'
            before = renderer.json.loads(manifest_file.read_bytes())
            header = fixture / 'oracle.inc'
            expected = header.read_bytes()
            header.unlink()
            script = fixture / 'render.py'
            script.write_bytes(script.read_bytes() + b'\n')
            with mock.patch.object(renderer, 'HERE', fixture), mock.patch.object(renderer.oracle_manifest, 'ROOT', copy_root):
                with mock.patch.object(sys, 'argv', ['render.py']):
                    self.assertEqual(renderer.main(), 0)
                after = renderer.json.loads(manifest_file.read_bytes())
                self.assertEqual(header.read_bytes(), expected)
                self.assertEqual(after, {
                    **before,
                    'input_sha256': {**before['input_sha256'],
                                     renderer.NATIVE_INPUT: renderer.oracle_manifest.digest(native.read_bytes())},
                    'sha256': {**before['sha256'],
                               'render.py': renderer.oracle_manifest.digest(script.read_bytes())},
                })
                with mock.patch.object(sys, 'argv', ['render.py', '--check']):
                    self.assertEqual(renderer.main(), 0)
                changed = native.read_text().replace('kPpTripId[] = {{17}', 'kPpTripId[] = {{18}')
                self.assertNotEqual(native.read_text(), changed)
                native.write_text(changed)
                sealed = manifest_file.read_bytes()
                with mock.patch.object(sys, 'argv', ['render.py']):
                    with self.assertRaisesRegex(ValueError, 'native input differs from captured rows'):
                        renderer.main()
                self.assertEqual(manifest_file.read_bytes(), sealed)
                self.assertEqual(header.read_bytes(), expected)

    def test_writer_refuses_to_reseal_changed_captured_answers(self):
        renderer = self.renderer()
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / 'parity'
            copy_fixture(fixture)
            original_manifest = (fixture / 'manifest.json').read_bytes()
            expected_header = (fixture / 'oracle.inc').read_bytes()
            answers = fixture / 'spatial_error_parity.json'
            answers.write_bytes(answers.read_bytes() + b'\n')
            with mock.patch.object(renderer, 'HERE', fixture), mock.patch.object(sys, 'argv', ['render.py']):
                with self.assertRaisesRegex(renderer.oracle_manifest.StoredOracleError, 'spatial_error_parity.json'):
                    renderer.main()
            self.assertEqual((fixture / 'manifest.json').read_bytes(), original_manifest)
            self.assertEqual((fixture / 'oracle.inc').read_bytes(), expected_header)

    def test_writer_rejects_missing_environment_before_writing(self):
        renderer = self.renderer()
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / 'parity'
            copy_fixture(fixture)
            manifest = renderer.json.loads((fixture / 'manifest.json').read_bytes())
            del manifest['input_sha256'][renderer.CAPTURE_ENVIRONMENT]
            broken = renderer.oracle_manifest.encode(manifest)
            (fixture / 'manifest.json').write_bytes(broken)
            header = (fixture / 'oracle.inc').read_bytes()
            with mock.patch.object(renderer, 'HERE', fixture), mock.patch.object(sys, 'argv', ['render.py']):
                with self.assertRaises(renderer.oracle_manifest.StoredOracleError):
                    renderer.main()
            self.assertEqual((fixture / 'manifest.json').read_bytes(), broken)
            self.assertEqual((fixture / 'oracle.inc').read_bytes(), header)

    def test_native_input_changes_fail_but_unrelated_source_changes_preserve_answers(self):
        renderer = self.renderer()
        source = (renderer.oracle_manifest.ROOT / renderer.NATIVE_INPUT).read_text()
        expected = (renderer.HERE / 'oracle.inc').read_bytes()
        for old, new in (
            ('kPpTripId[] = {{17}', 'kPpTripId[] = {{18}'),
            ('kPpBldgGeomWkb[] = {"01', 'kPpBldgGeomWkb[] = {"00'),
            ('kPpBldgRows = 20;', 'kPpBldgRows = 19;'),
            ('', '// Unrelated oracle case or comment.\n'),
        ):
            with self.subTest(input=old), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'native.inc'
                if old:
                    self.assertEqual(source.count(old), 1)
                    path.write_text(source.replace(old, new))
                else:
                    path.write_text(source + new)
                with mock.patch.object(renderer, 'NATIVE_INPUT', str(path)):
                    if old:
                        with self.assertRaisesRegex(ValueError, 'native input differs'):
                            renderer.render()
                    else:
                        self.assertEqual(renderer.render(), expected)
