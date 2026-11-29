# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PEP 517 wheel adapter for the existing producer build owner.

Metadata needs no CUDA environment or wheel. Building bootstraps the pinned
toolchain unless an isolated installed prefix is selected. uv owns resolution,
installation and wheel caching; build.py owns source verification and compilation.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

HERE = Path(__file__).resolve().parent


def validate():
    from build import checked
    manifest = json.loads((HERE / 'manifest.json').read_text())
    checked(HERE / 'owner-release.patch', manifest['patch_sha256'])
    project = tomllib.loads((HERE / 'pyproject.toml').read_text())['project']
    if project['version'] != manifest['version']:
        raise ValueError('producer metadata version differs from source manifest')


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    validate()
    native = os.environ.get('CUGEO_PYLIBCUDF_NATIVE_ENV')
    root = Path(os.environ.get('CUGEO_PYLIBCUDF_BUILD_ROOT', HERE.parents[2] / 'build/dev/pylibcudf-source')).resolve()
    arch = os.environ.get('CUGEO_PYLIBCUDF_ARCH', '89')
    root.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='producer-', dir=root))
    if native:
        subprocess.run([sys.executable, str(HERE / 'build.py'), '--native-env', native,
                        '--work-dir', str(attempt / 'build'), '--wheel-dir', str(attempt / 'wheels'),
                        '--arch', arch, '--jobs', '6'], check=True)
        build = attempt / 'build'
    else:
        env = dict(os.environ, CUGEO_PYLIBCUDF_WHEEL_DIR=str(attempt / 'wheels'))
        subprocess.run([str(HERE.parent / 'build_native.sh'), '--prefix', str(attempt / 'native'),
                        '--arch', arch, '--jobs', '6', 'env', 'pylibcudf'], env=env, check=True)
        build = attempt / 'native/pylibcudf-build'
    receipt = json.loads((build / 'build-receipt.json').read_text())
    wheel = Path(receipt['wheel'])
    from build import checked
    checked(wheel, receipt['wheel_sha256'])
    shutil.copyfile(wheel, Path(wheel_directory) / wheel.name)
    return wheel.name
