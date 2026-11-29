# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The local producer supplies locked metadata without CUDA and scopes GPU qualification."""
import ast
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ProducerPackage(unittest.TestCase):
    def test_command_logs_keep_complete_output_and_original_failure(self):
        spec = importlib.util.spec_from_file_location('producer_build', ROOT / 'tools/pylibcudf/build.py')
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        early_out, early_err = b'early stdout\n', b'early stderr\n'
        later = b''.join(f'later {i}\n'.encode() for i in range(64))
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            for status in (0, 17):
                with self.subTest(status=status):
                    logs, commands = cwd / str(status), []
                    argv = [sys.executable, '-c',
                            f'import os,sys;os.write(1,{early_out!r});os.write(2,{early_err!r});'
                            f'os.write(1,{later!r});sys.exit({status})']
                    if status:
                        with self.assertRaises(subprocess.CalledProcessError) as failed:
                            build.run(argv, env=os.environ, cwd=cwd, commands=commands, logs=logs)
                        self.assertEqual(failed.exception.returncode, status)
                        self.assertEqual(failed.exception.cmd, argv)
                    else:
                        build.run(argv, env=os.environ, cwd=cwd, commands=commands, logs=logs)
                    association = json.loads((logs / 'commands.json').read_text())
                    self.assertEqual(association, commands)
                    self.assertEqual(association, [{'argv': argv, 'cwd': str(cwd),
                                                    'log': 'command-1.log', 'returncode': status}])
                    self.assertEqual((logs / association[0]['log']).read_bytes(), early_out + early_err + later)

    def test_lock_selects_the_repair_only_on_the_qualified_platform(self):
        from packaging.markers import Marker, default_environment

        lock = tomllib.loads((ROOT / 'uv.lock').read_text())
        package = next(p for p in lock['package'] if p['name'] == 'cugeo-geometry')
        for group in ('cudf', 'test'):
            dependencies = [p for p in package['dev-dependencies'][group] if p['name'] == 'pylibcudf-cu13']
            for system, machine in [('linux', 'x86_64'), ('linux', 'aarch64'), ('linux', 'ppc64le'), ('darwin', 'arm64'), ('win32', 'AMD64')]:
                with self.subTest(group=group, system=system, machine=machine):
                    environment = default_environment() | {'sys_platform': system, 'platform_machine': machine}
                    selected = [p for p in dependencies if Marker(p['marker']).evaluate(environment)]
                    if system != 'linux':
                        self.assertEqual(selected, [])
                    else:
                        self.assertEqual(len(selected), 1)
                        qualified = machine in ('x86_64', 'aarch64')
                        self.assertEqual(selected[0]['version'], '26.10.2+cugeo.arrowowner' if qualified else '26.10.2')
                        self.assertEqual('directory' in selected[0]['source'], qualified)

    def copy_project(self, directory):
        project = Path(directory) / 'cugeo-geometry'
        project.mkdir()
        for name in ['pyproject.toml', 'uv.lock']:
            shutil.copyfile(ROOT / name, project / name)
        proj = project.parent / 'cugeo-proj'
        proj.mkdir()
        shutil.copyfile(ROOT.parent / 'cugeo-proj/pyproject.toml', proj / 'pyproject.toml')
        shutil.copytree(ROOT / 'tools/pylibcudf', project / 'tools/pylibcudf',
                        ignore=shutil.ignore_patterns('__pycache__'))
        return project

    def command(self, project, *arguments):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('CUGEO_PYLIBCUDF_') and k not in ['VIRTUAL_ENV', 'UV_PROJECT_ENVIRONMENT']}
        env['UV_PROJECT_ENVIRONMENT'] = str(project.parent / 'env')
        return subprocess.run(['uv', *arguments, '--project', str(project)],
                              env=env, capture_output=True, text=True)

    def test_locked_metadata_needs_no_wheel_or_native_toolchain(self):
        with tempfile.TemporaryDirectory() as directory:
            project = self.copy_project(directory)
            result = self.command(project, 'lock', '--check')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((project.parent / 'build').exists())

    def test_locked_eager_export_selects_the_source_producer_in_a_fresh_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            project = self.copy_project(directory)
            result = self.command(project, 'export', '--locked', '--no-default-groups',
                                  '--group', 'cudf', '--extra', 'geopandas',
                                  '--no-emit-project', '--no-hashes')
            self.assertEqual(result.returncode, 0, result.stderr)
            requirements = [line.split(';')[0].strip() for line in result.stdout.splitlines()]
            self.assertIn('./tools/pylibcudf', requirements)
            for name in ('cudf-cu13==26.10.2', 'rmm-cu13==26.10.0', 'geopandas==1.1.4'):
                self.assertIn(name, requirements)
            self.assertFalse((project.parent / 'build').exists())

    def build_producer(self, project, **overrides):
        env = {k: v for k, v in os.environ.items() if not k.startswith('CUGEO_PYLIBCUDF_')}
        env.update(CUGEO_PYLIBCUDF_NATIVE_ENV=str(project.parent / 'absent-native-prefix'),
                   CUGEO_PYLIBCUDF_BUILD_ROOT=str(project.parent / 'builds'))
        env.update(overrides)
        env = {key: value for key, value in env.items() if value is not None}
        return subprocess.run(['uv', 'build', '--wheel', '--out-dir', str(project.parent / 'producer-dist'),
                               str(project / 'tools/pylibcudf')],
                              env=env,
                              capture_output=True, text=True)

    def test_tampered_patch_fails_before_build(self):
        with tempfile.TemporaryDirectory() as directory:
            project = self.copy_project(directory)
            patch = project / 'tools/pylibcudf/owner-release.patch'
            patch.write_bytes(patch.read_bytes() + b'\n')
            result = self.build_producer(project)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('sha256 mismatch', result.stderr)
            self.assertFalse((project.parent / 'env').exists())

    def test_actual_uv_backend_resolves_producer_roots_before_prefix_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            project = self.copy_project(directory)
            package = project / 'tools/pylibcudf'
            for root, expected in [(None, project.parent / 'build/dev/pylibcudf-source'),
                                   ('', package), ('relative-producer', package / 'relative-producer'),
                                   (str(project.parent / 'absolute-producer'), project.parent / 'absolute-producer')]:
                with self.subTest(root=root):
                    result = self.build_producer(project, CUGEO_PYLIBCUDF_BUILD_ROOT=root)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('absent-native-prefix', result.stderr)
                    self.assertTrue(list(expected.glob('producer-*')), result.stderr)
                    self.assertFalse(list((project.parent / 'producer-dist').glob('*.whl')))

    def test_missing_selected_native_prefix_fails_at_actual_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            project = self.copy_project(directory)
            result = self.build_producer(project)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('absent-native-prefix', result.stderr)
            self.assertFalse(list((project.parent / 'producer-dist').glob('*.whl')))
            (project.parent / 'absent-native-prefix').mkdir()
            result = self.build_producer(project)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('missing pinned native build tool', result.stderr)
            self.assertFalse(list((project.parent / 'producer-dist').glob('*.whl')))

    def test_registration_requires_the_qualified_platform_and_gpu_flag(self):
        node = next(n for n in ast.parse((ROOT / 'tests/test_cugeo.py').read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == 'PylibcudfOwner')
        for system, machine, gpu, skipped in [('linux', 'x86_64', '1', 0), ('linux', 'aarch64', '1', 0),
                                             ('linux', 'aarch64', '0', 2), ('linux', 'ppc64le', '1', 2),
                                             ('darwin', 'arm64', '1', 2), ('win32', 'AMD64', '1', 2),
                                             ('linux', 'x86_64', '0', 2)]:
            with self.subTest(system=system, machine=machine, gpu=gpu):
                scope = {'unittest': unittest, 'os': types.SimpleNamespace(environ={'CUGEO_RUN_GPU_TESTS': gpu}),
                         'sys': types.SimpleNamespace(platform=system),
                         'platform': types.SimpleNamespace(machine=lambda: machine)}
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'test_cugeo.py', 'exec'), scope)
                case = scope['PylibcudfOwner']
                calls = []
                case._check_exports = lambda self, count: calls.append(count)
                result = unittest.TextTestRunner(stream=io.StringIO()).run(unittest.defaultTestLoader.loadTestsFromTestCase(case))
                self.assertEqual(len(result.skipped), skipped)
                self.assertEqual(calls, [] if skipped else [8, 24])
                self.assertTrue(result.wasSuccessful())


if __name__ == '__main__':
    unittest.main()
