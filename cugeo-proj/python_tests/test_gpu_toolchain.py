# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native runner tool-boundary checks; compilation stops at the Cargo CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.cugeo_proj_dev.build.contract import cuda_environment

ROOT = Path(__file__).resolve().parents[1]


class GpuToolchain(unittest.TestCase):
    def test_conda_target_sdk_excludes_unrelated_prefix_libraries(self):
        for target in ('sbsa-linux', 'x86_64-linux'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temporary:
                prefix = Path(temporary)
                (prefix/'bin').mkdir()
                compiler = prefix/'bin/nvcc'
                compiler.write_text('#!/bin/sh\nexit 0\n')
                compiler.chmod(0o755)
                (prefix/'lib').mkdir()
                (prefix/'lib/libcurl.so').touch()
                sdk = prefix/'targets'/target
                (sdk/'include').mkdir(parents=True)
                (sdk/'include/cuda_runtime.h').touch()
                (sdk/'lib/stubs').mkdir(parents=True)
                (sdk/'lib/libcudart.so').touch()
                (sdk/'lib/stubs/libcuda.so').touch()
                (prefix/'lib/libcudart.so').symlink_to(sdk/'lib/libcudart.so')
                selected = cuda_environment({'CUDACXX': str(compiler)})
                self.assertEqual(selected['CUDA_PATH'], str(sdk))
                self.assertTrue((Path(selected['CUDA_PATH'])/'include/cuda_runtime.h').is_file())
                self.assertEqual(selected['LD_LIBRARY_PATH'], str(sdk/'lib'))
                self.assertEqual(selected['LIBRARY_PATH'].split(os.pathsep),
                                 [str(sdk/'lib'), str(sdk/'lib/stubs')])
                (sdk/'include/cuda_runtime.h').unlink()
                with self.assertRaises(ValueError):
                    cuda_environment({'CUDACXX': str(compiler)})

    def test_real_toolkit_resolution_keeps_driver_stubs_link_only(self):
        for layout in ('lib64', 'lib', 'targets/aarch64-linux/lib'):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                sdk, tools = root/'sdk', root/'bin'
                (sdk/'bin').mkdir(parents=True)
                tools.mkdir()
                compiler = sdk/'bin/nvcc'
                compiler.write_text('#!/bin/sh\nexit 0\n')
                compiler.chmod(0o755)
                (tools/'nvcc').symlink_to(compiler)
                runtime = sdk/layout
                headers = (runtime.parent if layout.startswith('targets/') else sdk)/'include'
                headers.mkdir(parents=True)
                (headers/'cuda_runtime.h').touch()
                (runtime/'stubs').mkdir(parents=True)
                (runtime/'libcudart.so').touch()
                (runtime/'stubs/libcuda.so').touch()
                env = {'PATH': str(tools), 'LIBRARY_PATH': '/ordinary/link',
                       'LD_LIBRARY_PATH': '/ordinary/runtime'}
                selected = cuda_environment(env)
                self.assertEqual(selected['CUDACXX'], str(compiler))
                self.assertEqual(selected['CUDA_PATH'], str(headers.parent))
                self.assertEqual(selected['LIBRARY_PATH'].split(os.pathsep),
                                 [str(runtime), str(runtime/'stubs'), '/ordinary/link'])
                self.assertEqual(selected['LD_LIBRARY_PATH'].split(os.pathsep),
                                 [str(runtime), '/ordinary/runtime'])
                with self.assertRaises((OSError, ValueError)):
                    cuda_environment(env | {'CUDACXX': str(root/'missing-compiler')})
                (runtime/'libcudart.so').unlink()
                with self.assertRaises(ValueError):
                    cuda_environment(env)

    def test_ci_home_uses_path_rustup_tools_and_preserves_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            tools, sdk = work/'bin', work/'sdk'
            tools.mkdir()
            (sdk/'bin').mkdir(parents=True)
            (sdk/'lib').mkdir()
            (sdk/'lib/libcudart.so').touch()
            (sdk/'include').mkdir()
            (sdk/'include/cuda_runtime.h').touch()
            compiler = sdk/'bin/nvcc'
            compiler.write_text('#!/bin/sh\nexit 0\n')
            compiler.chmod(0o755)
            (tools/'nvcc').symlink_to(compiler)
            (tools/'nvidia-smi').write_text('#!/bin/sh\necho 8.9\n')
            (tools/'nvidia-smi').chmod(0o755)
            for name in ('cargo', 'explicit-cargo'):
                tool = tools/name
                tool.write_text(f'#!{sys.executable}\n' +
                    'import json, os\nfrom pathlib import Path\n'
                    'assert Path("rust-toolchain.toml").is_file()\n'
                    'Path(os.environ["RECORD"]).write_text(json.dumps({key:os.environ.get(key) '
                    'for key in ("RUSTC", "CUDACXX", "RUSTUP_HOME", "CARGO_HOME")}))\n'
                    'raise SystemExit(43)\n')
                tool.chmod(0o755)
            env = {**os.environ, 'HOME': str(work/'ci-home'), 'CARGO_HOME': str(work/'cargo-home'),
                   'RUSTUP_HOME': str(work/'rustup-home'), 'PATH': str(tools)+os.pathsep+os.defpath,
                   'RECORD': str(work/'record.json'), 'CUDACXX': str(tools/'nvcc')}
            env.pop('CARGO', None)
            env.pop('RUSTC', None)
            env.pop('CUGEO_PROJ_GPU_LOG_DIR', None)
            for overrides in ({}, {'CARGO': str(tools/'explicit-cargo'), 'RUSTC': '/explicit/rustc'}):
                with self.subTest(overrides=overrides):
                    result = subprocess.run(['bash', str(ROOT/'tools/test-gpu.sh')], cwd=work,
                        env=env | overrides, capture_output=True, text=True, check=False)
                    self.assertEqual(result.returncode, 43, result.stdout+result.stderr)
                    record = json.loads((work/'record.json').read_text())
                    self.assertEqual(record['RUSTC'], overrides.get('RUSTC', 'rustc'))
                    self.assertEqual(record['CUDACXX'], str(compiler))
                    self.assertEqual(record['RUSTUP_HOME'], env['RUSTUP_HOME'])
                    self.assertEqual(record['CARGO_HOME'], env['CARGO_HOME'])

    def test_toolchain_probe_preserves_parent_native_receipts(self):
        with tempfile.TemporaryDirectory() as temporary:
            evidence = Path(temporary)
            seeded = {'expected.txt': b'native_case\n', 'results.tsv': b'native_case\t0\n',
                      'native_case.log': b'PASS: parent native run\n'}
            for name, payload in seeded.items():
                (evidence/name).write_bytes(payload)
            env = {**os.environ, 'CUGEO_PROJ_GPU_LOG_DIR': str(evidence),
                   'PYTHONPATH': str(ROOT), 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'}
            env.pop('PYTEST_ADDOPTS', None)
            env.pop('PYTEST_PLUGINS', None)
            result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                f'{Path(__file__).resolve()}::GpuToolchain::'
                'test_ci_home_uses_path_rustup_tools_and_preserves_explicit_overrides'],
                cwd=evidence, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual({path.name: path.read_bytes() for path in evidence.iterdir()}, seeded)
