#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned owner-release producer wheel in a fresh directory.

The native environment supplies only the compiler and CUDA toolkit; exact stock
Python build dependencies supply libcudf/RMM headers and libraries. Source and
patch hashes fail closed. Existing work directories and wheels are refused.
Only a newly created builder environment is changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'sha256 mismatch: {path}')


def run(argv, *, env, cwd, commands, logs):
    """Persist merged output and command association, including nonzero command results."""
    logs.mkdir(parents=True, exist_ok=True)
    output = logs / f'command-{len(commands) + 1}.log'
    commands.append({'argv': [str(a) for a in argv], 'cwd': str(cwd), 'log': output.name})
    association = logs / 'commands.json'
    association.write_text(json.dumps(commands, indent=2) + '\n')
    print('+', ' '.join(str(a) for a in argv), f'(log: {output})', flush=True)
    with output.open('wb') as sink, subprocess.Popen(argv, cwd=cwd, env=env,
                                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        while block := proc.stdout.read1(65536):
            sink.write(block)
            sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()
        status = proc.wait()
    commands[-1]['returncode'] = status
    association.write_text(json.dumps(commands, indent=2) + '\n')
    if status:
        raise subprocess.CalledProcessError(status, argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-env', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--wheel-dir', type=Path, required=True)
    parser.add_argument('--arch', type=int, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    machine = platform.machine()
    if platform.system() != 'Linux' or machine not in ('x86_64', 'aarch64'):
        parser.error('the local wheel install contract requires Linux x86_64 or aarch64')
    triplet = f'{machine}-conda-linux-gnu'
    wheel_platform = f'manylinux_2_39_{machine}'
    if args.jobs < 1 or args.arch < 1:
        parser.error('--jobs and --arch must be positive')
    native = args.native_env.resolve(strict=True)
    work = args.work_dir.resolve()
    wheels = args.wheel_dir.resolve()
    compiler = native / f'bin/{triplet}-g++'
    for required in [compiler, native / f'bin/{triplet}-gcc', native / 'bin/nvcc',
                     native / 'lib/libcudart.so']:
        if not required.is_file():
            parser.error(f'missing pinned native build tool: {required}')
    runtime_lib = (native / 'lib/libcudart.so').resolve(strict=True).parent
    manifest = json.loads((HERE / 'manifest.json').read_text())
    checked(HERE / 'owner-release.patch', manifest['patch_sha256'])
    wheel_name = f"pylibcudf_cu13-{manifest['version']}-cp311-abi3-{wheel_platform}.whl"
    if work.exists() or (wheels / wheel_name).exists():
        parser.error('use a fresh work directory and a wheel directory without this artifact')
    work.mkdir(parents=True)
    wheels.mkdir(parents=True, exist_ok=True)
    commands = []
    logs = work / 'logs'
    env = dict(os.environ)
    env.pop('VIRTUAL_ENV', None)
    env.pop('UV_PROJECT_ENVIRONMENT', None)
    env['SOURCE_DATE_EPOCH'] = '1787687551'
    env['GIT_CEILING_DIRECTORIES'] = str(work)
    for key in ['CARGO_BUILD_JOBS', 'CMAKE_BUILD_PARALLEL_LEVEL', 'MAX_JOBS',
                'UV_CONCURRENT_BUILDS', 'CTEST_JOBS', 'CUGEO_RUNNER_JOB_CPUS']:
        env[key] = str(args.jobs)
    env.setdefault('UV_CACHE_DIR', str(work / 'uv-cache'))
    env['TMPDIR'] = str(work / 'tmp')
    (work / 'tmp').mkdir()
    archive = work / 'cudf.tar.gz'
    urllib.request.urlretrieve(manifest['source_url'], archive)
    checked(archive, manifest['source_sha256'])
    with tarfile.open(archive) as source:
        source.extractall(work, filter='data')
    source = work / 'cudf-26.10.02'
    checked(source / manifest['interop_path'], manifest['interop_before_sha256'])
    run(['patch', '--batch', '-p1', '-i', HERE / 'owner-release.patch'],
        env=env, cwd=source, commands=commands, logs=logs)
    checked(source / manifest['interop_path'], manifest['interop_after_sha256'])
    package = source / 'python/pylibcudf'
    (package / 'pylibcudf/VERSION').write_text('26.10.02+cugeo.arrowowner\n')
    metadata = package / 'pyproject.toml'
    text = metadata.read_text()
    section = '[tool.rapids-build-backend]\n'
    if text.count(section) != 1:
        raise ValueError('missing or ambiguous upstream build-backend configuration')
    metadata.write_text(text.replace(section, section + 'commit-files = []\n'))
    (package / 'pylibcudf/GIT_COMMIT').write_text(manifest['source_commit'] + '\n')
    builder = work / 'builder'
    run(['uv', 'venv', '--python', '3.12.13', builder], env=env, cwd=work, commands=commands, logs=logs)
    python = builder / 'bin/python'
    run(['uv', 'pip', 'install', '--python', python, '--require-hashes', '-r', HERE / 'build-requirements.txt'],
        env=env, cwd=work, commands=commands, logs=logs)
    env.update(PATH=f"{builder / 'bin'}:{native / 'bin'}:{env['PATH']}",
               CMAKE_PREFIX_PATH=str(native), CC=str(native / f'bin/{triplet}-gcc'),
               CXX=str(compiler), CUDACXX=str(native / 'bin/nvcc'), CUDA_HOME=str(native),
               LD_LIBRARY_PATH=f"{native / 'lib'}:{runtime_lib}",
               RAPIDS_CUDA_VERSION='13.4')
    run(['uv', 'build', '--wheel', '--no-build-isolation', '--python', python,
         '--out-dir', work / 'raw-wheels', f'--config-setting=cmake.define.CMAKE_CUDA_ARCHITECTURES={args.arch}',
         f'--config-setting=cmake.define.CMAKE_CUDA_HOST_COMPILER={compiler}',
         '--config-setting=cmake.define.CMAKE_CXX_FLAGS=-idirafter /usr/include',
         f"--config-setting=cmake.define.rapids-cmake-sha={manifest['rapids_cmake_commit']}", package],
        env=env, cwd=work, commands=commands, logs=logs)
    raw_wheel = next((work / 'raw-wheels').glob('*.whl'))
    normalized = work / 'normalized-wheels' / raw_wheel.name
    run([python, HERE / 'wheel_paths.py', raw_wheel, normalized],
        env=env, cwd=work, commands=commands, logs=logs)
    run([python, '-m', 'auditwheel', 'repair', '--plat', wheel_platform,
         '--only-plat', '--exclude', 'libcudf.so', '--exclude', 'libnvcomp.so.*',
         '--exclude', 'libkvikio.so', '--exclude', 'librapids_logger.so',
         '--exclude', 'librmm.so', '-w', wheels, normalized],
        env=env, cwd=work, commands=commands, logs=logs)
    wheel = wheels / wheel_name
    run([python, HERE / 'wheel_paths.py', wheel], env=env, cwd=work, commands=commands, logs=logs)
    with zipfile.ZipFile(wheel) as contents:
        if contents.read('pylibcudf/GIT_COMMIT').decode().strip() != manifest['source_commit']:
            raise ValueError('wheel records a different upstream source commit')
        if hashlib.sha256(contents.read('pylibcudf/libcudf/interop.pxd')).hexdigest() != manifest['interop_after_sha256']:
            raise ValueError('wheel carries a different producer patch')
        if any('.libs/' in name for name in contents.namelist()):
            raise ValueError('wheel bundles runtime libraries')
    receipt = {'host_machine': machine, 'cuda_architectures': args.arch,
               'native_tools': {str(p): digest(p) for p in [compiler.resolve(), (native / 'bin/nvcc').resolve()]},
               'manifest': manifest, 'wheel': str(wheel), 'wheel_sha256': digest(wheel),
               'build_requirements_sha256': digest(HERE / 'build-requirements.txt'),
               'commands': commands, 'environment': {k: env[k] for k in [
                   'CC', 'CXX', 'CUDACXX', 'CUDA_HOME', 'CMAKE_PREFIX_PATH', 'LD_LIBRARY_PATH',
                   'RAPIDS_CUDA_VERSION', 'CMAKE_BUILD_PARALLEL_LEVEL']}}
    (work / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
