# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build isolated local inverse/helpers DSOs and the optimized native test driver.

Invoke through GPU admission with private Cargo/uv directories and an existing
CUDA-enabled cugeo-proj DSO and nvJPEG2000 SDK. No installation is performed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from build_identity import source_identity


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-run', type=Path, required=True)
    p.add_argument('--arch', required=True)
    p.add_argument('--physical-library', action='store_true',
                   help='Build the isolated native physical model and terrain adapter')
    p.add_argument('--erfa-prefix', type=Path, default=os.environ.get('CUGEO_NATIVE_ERFA_PREFIX'))
    p.add_argument('--kernel-library', type=Path,
                   help='Use a supplied immutable kernel artifact instead of compiling its source')
    p.add_argument('--session-library', action='store_true',
                   help='Build a private cfg-test cdylib for an in-process session')
    p.add_argument('--decoded-library', action='store_true',
                   help='Build the private warp API without any codec feature or SDK')
    a = p.parse_args()
    if a.physical_library:
        assert not (a.session_library or a.decoded_library or a.kernel_library)
        from physical_native.build import build
        build(a.output, a.gpu_run, a.arch, a.erfa_prefix)
        return
    assert not (a.session_library and a.decoded_library)
    private_library = a.session_library or a.decoded_library
    private_symbols = ['cugeo_local_warp_'+name for name in ('open','grid','run','grid_close','close')]
    private_symbols += ['cugeo_local_surface_' + name for name in (
        'dem_create', 'dem_release', 'dem_bytes', 'dem_upload', 'dem_upload_release',
        'dem_upload_bytes', 'geometry_plan_create_with_dem', 'geometry_prepare_with_dem')]
    if a.session_library:
        private_symbols += ['cugeo_local_ortho_session','cugeo_local_metadata_parse','cugeo_local_metadata_view','cugeo_local_metadata_release']
    assert a.arch.isdecimal() and not a.output.exists()
    subprocess.run([sys.executable, str(a.gpu_run), '--held'], check=True)
    for key in ('CARGO_HOME', 'CARGO_TARGET_DIR', 'UV_CACHE_DIR', 'CUGEO_PROJ_LIBRARY'):
        assert os.environ.get(key), 'explicit private/build input required: ' + key
    if not a.decoded_library:
        assert os.environ.get('NVJPEG2K_ROOT'), 'explicit codec SDK required'
    rust = subprocess.check_output(['rustc', '--version'], text=True).strip()
    assert rust.startswith('rustc 1.85.1 '), 'select pinned Rust1.85.1'
    root = Path(__file__).resolve().parents[2]
    dependency = source_identity(root)
    experiment = Path(__file__).resolve().parent
    contract = dict(line.split('=', 1) for line in (root / 'config/production-build.txt').read_text().splitlines()
                    if line and not line.startswith('#'))
    flags = contract['cuda.flags'].split(';')
    nvcc = os.environ.get('CUDACXX', str(Path(os.environ.get('CUDA_HOME', '/usr/local/cuda')) / 'bin/nvcc'))
    a.output.mkdir(parents=True)
    snapshots = a.output / 'source'
    snapshots.mkdir()
    names = ('build_cuda.py', 'build_identity.py', 'inverse.cu', 'inverse.h', 'candidate_index.cuh', 'device_grid.cuh', 'cast.cu', 'driver.rs', 'host_probe.rs', 'gpu_driver.rs', 'full_driver.rs', 'decode.rs', 'resident_driver.rs', 'session_driver.rs', 'metadata_driver.rs', 'warp_driver.rs', 'warp.h', 'session_io_audit.cpp')
    source_hashes = {name: sha(experiment / name) for name in names}
    for name in names:
        shutil.copy2(experiment / name, snapshots / name)
        assert sha(snapshots / name) == source_hashes[name]
    shared_names = ('kernels/cuda/geolocation_numeric.cuh', 'include/cugeo/raster/geolocation_cuda.h')
    shared_hashes = {name: sha(root / name) for name in shared_names}
    for name in shared_names:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
        assert sha(target) == shared_hashes[name]
    commands = []
    for source, library in [('cast.cu', 'libnative_ortho_helpers.so'), ('inverse.cu', 'libnative_ortho_inverse.so')]:
        if source == 'inverse.cu' and a.kernel_library:
            shutil.copy2(a.kernel_library, a.output / library)
            assert sha(a.kernel_library) == sha(a.output / library)
            continue
        command = [nvcc, *flags, '-shared', '--cudart=shared', '-arch=sm_' + a.arch, str(snapshots / source),
                   *(['-I' + str(snapshots / 'kernels/cuda'), '-I' + str(snapshots / 'include'), '-lcuda']
                     if source == 'inverse.cu' else []), '-o', str(a.output / library)]
        tick = time.perf_counter()
        subprocess.run(command, check=True)
        commands.append({'argv': command, 'wall_seconds': time.perf_counter() - tick})
    if not a.decoded_library:
        command = [nvcc, *flags, '-shared', '--cudart=shared', '-I' + str(Path(os.environ['NVJPEG2K_ROOT']) / 'include'),
                   str(snapshots / 'session_io_audit.cpp'), '-ldl', '-o', str(a.output / 'libnative_ortho_session_audit.so')]
        tick = time.perf_counter()
        subprocess.run(command, check=True)
        commands.append({'argv': command, 'wall_seconds': time.perf_counter() - tick})
    command = ['cargo', 'rustc' if private_library else 'test', '--release', '--locked', '--offline',
               '--manifest-path', str(root / 'Cargo.toml'), '--lib', '--features', 'cuda'+('' if a.decoded_library else ',nvjpeg2k')+(',roxmltree/positions' if a.session_library else ''),
               '--message-format=json-render-diagnostics']
    command += ['--crate-type', 'cdylib', '--', '--cfg', 'test'] if private_library else ['--no-run']
    build_environment = os.environ.copy()
    build_environment['RUSTFLAGS'] = (build_environment.get('RUSTFLAGS', '') + ' --cfg=cugeo_native_ortho').strip()
    if private_library:
        linker_name = subprocess.check_output(['cc', '-print-prog-name=ld'], text=True).strip()
        linker = Path(shutil.which(linker_name) or linker_name).resolve(strict=True)
        wrapper = a.output / 'session-linker'
        wrapper.write_text('''#!/usr/bin/env bash
set -euo pipefail
arguments=()
map_count=0
for argument in "$@"; do
  case "$argument" in
    --version-script=*)
      original=${argument#*=}
      grep -q '^CUGEO_RASTER_8.0 {' "$original"
      test "$(grep -c '^[[:space:]]*local:' "$original")" = 1
      sed '/^[[:space:]]*local:/i\\    ''' + '; '.join(private_symbols) + ''';' "$original" > ''' + shlex.quote(str(a.output / 'session.map')) + '''
      arguments+=(--version-script=''' + shlex.quote(str(a.output / 'session.map')) + ''')
      map_count=$((map_count + 1)) ;;
    *) arguments+=("$argument") ;;
  esac
done
if [[ $map_count -ne 0 ]]; then
  test "$map_count" = 1
  arguments+=(''' + ' '.join('--undefined='+name for name in private_symbols) + ''')
fi
exec ''' + shlex.quote(str(linker)) + ''' "${arguments[@]}"
''')
        wrapper.chmod(0o755)
        build_environment['CUGEO_RASTER_REAL_LD'] = str(wrapper)
    tick = time.perf_counter()
    with (a.output / 'cargo.jsonl').open('w') as log:
        subprocess.run(command, stdout=log, check=True, env=build_environment)
    commands.append({'argv': command, 'wall_seconds': time.perf_counter() - tick})
    artifacts = [json.loads(line) for line in (a.output / 'cargo.jsonl').read_text().splitlines()]
    if private_library:
        executables = [Path(p) for v in artifacts if v.get('reason') == 'compiler-artifact'
                       and v['target']['name'] == 'cugeo_raster' for p in v['filenames'] if p.endswith('.so')]
    else:
        executables = [Path(v['executable']) for v in artifacts if v.get('reason') == 'compiler-artifact'
                       and v.get('executable') and v['target']['name'] == 'cugeo_raster']
    assert len(executables) == 1, 'Cargo must identify one local session artifact'
    binary = a.output / ('libcugeo_raster.so' if private_library else 'cugeo-native-ortho')
    shutil.copy2(executables[0], binary)
    if private_library:
        symbols = subprocess.check_output(['nm', '-D', '--defined-only', str(binary)], text=True)
        assert all(name+'@@' in symbols for name in private_symbols)
    assert all(sha(experiment / name) == value for name, value in source_hashes.items()), 'source changed during build'
    assert all(sha(root / name) == value for name, value in shared_hashes.items()), 'shared source changed during build'
    assert source_identity(root) == dependency, 'raster source dependency changed during build'
    outputs = {name: {'path': str(a.output / name), 'sha256': sha(a.output / name)}
               for name in (binary.name, 'libnative_ortho_helpers.so', 'libnative_ortho_inverse.so', *([] if a.decoded_library else ['libnative_ortho_session_audit.so']))}
    record = {'source_head': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
              'source_sha256': source_hashes, 'shared_source_sha256': shared_hashes,
              'raster_dependency': dependency, 'commands': commands, 'rustc': rust,
              'rustflags': build_environment['RUSTFLAGS'],
              'nvcc': subprocess.check_output([nvcc, '--version'], text=True), 'cuda_flags': flags,
              'architecture': a.arch, 'outputs': outputs, 'private_cfg_test_cdylib': private_library, 'decoded_only': a.decoded_library,
              'supplied_kernel': str(a.kernel_library) if a.kernel_library else None,
              'kernel_source_correspondence': 'Build from retained source' if not a.kernel_library else 'Supplied artifact; use its producer provenance',
              'projector': {'path': os.environ['CUGEO_PROJ_LIBRARY'], 'sha256': sha(os.environ['CUGEO_PROJ_LIBRARY'])}}
    (a.output / 'BUILD.json').write_text(json.dumps(record, indent=2) + '\n')
    variables = {('CUGEO_LOCAL_SESSION_LIBRARY' if private_library else 'CUGEO_CUDA_TEST_BINARY'): str(binary),
                 'CUGEO_FULL_CAST_LIBRARY': str(a.output / 'libnative_ortho_helpers.so'),
                 'CUGEO_FULL_INVERSE_LIBRARY': str(a.output / 'libnative_ortho_inverse.so'),
                 'CUGEO_FULL_NATIVE_DECODE': '1'}
    if private_library:
        variables['CUGEO_RASTER_LIBRARY'] = str(binary)
        variables['LD_LIBRARY_PATH'] = ':'.join([str(Path(os.environ['CUGEO_PROJ_LIBRARY']).parent),
            *([str(Path(os.environ['NVJPEG2K_ROOT']) / 'lib'), str(Path(os.environ['NVJPEG2K_ROOT']) / 'lib64')] if not a.decoded_library else []),
            str(Path(os.environ.get('CUDA_HOME','/usr/local/cuda')) / 'lib64'),
            os.environ.get('LD_LIBRARY_PATH','')])
    (a.output / 'run.env').write_text(''.join('export ' + k + '=' + shlex.quote(v) + '\n' for k, v in variables.items()))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
