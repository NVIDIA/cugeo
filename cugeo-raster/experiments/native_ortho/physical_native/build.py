# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the isolated native physical library and CUDA terrain adapter."""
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


def build(output, gpu_run, arch, erfa_prefix):
    output = Path(output).resolve()
    assert arch.isdecimal() and not output.exists()
    subprocess.run([sys.executable, str(gpu_run), '--held'], check=True)
    assert erfa_prefix and (Path(erfa_prefix)/'BUILD.json').is_file(), 'pinned native ERFA build receipt required'
    erfa = json.loads((Path(erfa_prefix)/'BUILD.json').read_text())
    assert erfa['source_sha256'] == '17d6b24fe4846c65d5e7d8c362dcb08199dc63b30a236aedd73875cc83e1f6c0'
    assert sha(Path(erfa_prefix)/'lib/liberfa.a') == erfa['library_sha256']
    for key in ('CARGO_HOME','CARGO_TARGET_DIR','UV_CACHE_DIR'):
        assert os.environ.get(key), 'explicit isolated build environment required: '+key
    rust = subprocess.check_output(['rustc','--version'], text=True).strip()
    assert rust.startswith('rustc 1.85.1 ')
    native = Path(__file__).resolve().parent
    experiment = native.parent
    root = experiment.parents[1]
    dependency = source_identity(root)
    files = [*sorted(native.rglob('*.rs')), *sorted(native.rglob('*.py')), *sorted(native.rglob('*.h')),
             *sorted(native.rglob('*.cu')), *sorted(native.rglob('*.cpp')), native/'Cargo.toml', native/'Cargo.lock', experiment/'metadata_driver.rs',
             *sorted((experiment/'physical/cuda').glob('*.cu')), experiment/'build_identity.py']
    identity = {str(p.relative_to(experiment)):sha(p) for p in files}
    output.mkdir(parents=True)
    for path in files:
        target = output/'source'/path.relative_to(experiment)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path,target)
    contract = dict(line.split('=',1) for line in (root/'config/production-build.txt').read_text().splitlines()
                    if line and not line.startswith('#'))
    flags = contract['cuda.flags'].split(';')
    cuda = Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))
    nvcc = os.environ.get('CUDACXX',str(cuda/'bin/nvcc'))
    commands=[]
    def run(argv, **kwargs):
        tick=time.monotonic()
        subprocess.run(argv,check=True,**kwargs)
        commands.append(dict(argv=argv,wall_seconds=time.monotonic()-tick))
    terrain = output/'libcugeo_physical_terrain.so'
    run([nvcc,*flags,'-shared','--cudart=shared','-arch=sm_'+arch,'-I'+str(cuda/'include/cccl'),
         str(output/'source/physical_native/terrain/adapter.cu'),'-lcuda','-ldl','-o',str(terrain)])
    env = os.environ.copy()
    env['CUGEO_NATIVE_ERFA_PREFIX']=str(Path(erfa_prefix).resolve())
    symbols = ['cugeo_local_physical_'+n for n in ('open','plan','host_view','sun_vectors','sun_state','describe','bytes_release','compute','wait','query','close')]
    symbols += ['cugeo_local_physical_' + n for n in (
        'open_shared', 'resources_create', 'resources_close', 'resources_terrain',
        'resources_terrain_clear', 'resources_terrain_evict_unused',
        'resources_terrain_info', 'preload_terrain')]
    symbols += ['cugeo_local_metadata_'+n for n in ('parse','view','release')]
    linker_name = subprocess.check_output(['cc','-print-prog-name=ld'],text=True).strip()
    linker = Path(shutil.which(linker_name) or linker_name).resolve(strict=True)
    wrapper = output/'physical-linker'
    wrapper.write_text('''#!/usr/bin/env bash
set -euo pipefail
physical=0
for argument in "$@"; do
  case "$argument" in */libcugeo_local_physical.so) physical=1 ;; esac
done
if [[ $physical -eq 0 ]]; then
  exec '''+shlex.quote(str(linker))+''' "$@"
fi
arguments=()
for argument in "$@"; do
  case "$argument" in
    --version-script=*)
      original=${argument#*=}
      grep -q '^CUGEO_RASTER_8.0 {' "$original"
      test "$(grep -c '^[[:space:]]*local:' "$original")" = 1
      sed '/^[[:space:]]*local:/i\\    '''+'; '.join(symbols)+''';' "$original" > '''+shlex.quote(str(output/'physical.map'))+'''
      arguments+=(--version-script='''+shlex.quote(str(output/'physical.map'))+''') ;;
    *) arguments+=("$argument") ;;
  esac
done
exec '''+shlex.quote(str(linker))+''' "${arguments[@]}" '''+' '.join('--undefined='+n for n in symbols)+'''\n''')
    wrapper.chmod(0o755)
    env['CUGEO_RASTER_REAL_LD']=str(wrapper)
    manifest = output/'source/physical_native/Cargo.toml'
    manifest.write_text(manifest.read_text().replace('path = "../../.."', 'path = '+json.dumps(str(root))))
    with (output/'cargo.jsonl').open('w') as log:
        run(['cargo','build','--release','--locked','--offline','--manifest-path',str(manifest),
             '--message-format=json-render-diagnostics'],env=env,stdout=log)
    entries=[json.loads(line) for line in (output/'cargo.jsonl').read_text().splitlines()]
    artifacts=[Path(p) for e in entries if e.get('reason')=='compiler-artifact' and e['target']['name']=='cugeo_local_physical'
               for p in e['filenames'] if p.endswith('.so')]
    assert len(artifacts)==1
    library=output/'libcugeo_local_physical.so'
    shutil.copy2(artifacts[0],library)
    exports = subprocess.check_output(['nm','-D','--defined-only',str(library)],text=True)
    exported = {line.split()[-1].split('@@', 1)[0] for line in exports.splitlines() if line.split()}
    assert set(symbols) <= exported, 'missing private physical ABI export'
    standalone=output/'physical-standalone'
    run(['c++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math','-I'+str(cuda/'include'),
         str(output/'source/physical_native/standalone.cpp'),'-lcuda','-ldl','-o',str(standalone)])
    live_source_still_matches = all(sha(experiment/name)==value for name,value in identity.items())
    assert live_source_still_matches, 'physical source changed during build'
    assert source_identity(root) == dependency, 'raster source dependency changed during build'
    outputs={p.name:dict(path=str(p),sha256=sha(p)) for p in (library,terrain,standalone)}
    record=dict(source_head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        raster_dependency=dependency,
        source_sha256=identity,rustc=rust,nvcc=subprocess.check_output([nvcc,'--version'],text=True),
        architecture=arch,cuda_flags=flags,commands=commands,outputs=outputs,erfa=erfa,
        production_exports_changed=False,python_runtime_dependency=False,
        live_source_still_matches=live_source_still_matches,
        snapshot_manifest_path_rewrite=str(root))
    (output/'BUILD.json').write_text(json.dumps(record,indent=2)+'\n')
    variables=dict(CUGEO_PHYSICAL_MODEL_LIBRARY=str(library),CUGEO_PHYSICAL_TERRAIN_LIBRARY=str(terrain))
    (output/'run.env').write_text(''.join('export '+k+'='+shlex.quote(v)+'\n' for k,v in variables.items()))
    print(json.dumps(dict(outputs=outputs,source_head=record['source_head']),indent=2))
