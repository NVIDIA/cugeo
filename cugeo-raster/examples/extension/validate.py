#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage and execute the public native consumer against an installed prefix."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_artifact(path, expected):
    if digest(path) != expected:
        raise ValueError(f'substituted installed artifact: {path}')


def validate_report(path, language):
    packet = json.loads(path.read_text())
    if packet.get('language') != language or type(packet.get('comparisons')) is not int or packet['comparisons'] <= 0:
        raise ValueError('missing or empty analytic comparison population')
    return packet


def validate_python_report(path, c_layout):
    packet = validate_report(path, 'python')
    expected = {name: {key.removeprefix(name+'.'): value for key, value in c_layout.items()
                       if key.startswith(name+'.')} for name in ('Raster', 'Error')}
    layouts = packet.get('layouts')
    if not isinstance(layouts, dict) or layouts.keys() != expected.keys():
        raise ValueError('incomplete or unexpected Python ABI records')
    for name, fields in expected.items():
        values = layouts[name]
        if not isinstance(values, dict) or values.keys() != fields.keys():
            raise ValueError(f'incomplete or unexpected Python ABI fields: {name}')
        if any(type(value) is not int for value in values.values()) or values != fields:
            raise ValueError(f'installed Python/C layout mismatch: {name}')
    return packet


def python_environment(prefix):
    environment = dict(os.environ)
    for name in ('CUGEO_RASTER_LIBRARY', 'CUGEO_PROJ_LIBRARY', 'CUGEO_RASTER_EXAMPLE_LIBRARY',
                 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'PYTHONPATH', 'PYTHONHOME'):
        environment.pop(name, None)
    environment.update(CUGEO_RASTER_LIBRARY=str(prefix/'lib/libcugeo_raster.so'),
                       CUGEO_PROJ_LIBRARY=str(prefix/'lib/libcugeo_proj.so'),
                       CUGEO_RASTER_EXAMPLE_LIBRARY=str(prefix/'lib/libcugeo_raster_example.so'),
                       LD_LIBRARY_PATH=str(prefix/'lib'))
    return environment


def validate_output_parent(parent, source, prefix):
    parent = parent.resolve()
    roots = [source.resolve(), prefix.resolve()]
    if source.parent.name == 'examples':
        roots.append(source.parent.parent.resolve())
    for path in (source, parent):
        probe = path
        while not probe.exists():
            probe = probe.parent
        result = subprocess.run(['git', '-C', str(probe), 'rev-parse', '--show-toplevel'],
                                text=True, capture_output=True)
        if result.returncode == 0:
            roots.append(Path(result.stdout.strip()).resolve())
    if any(parent.is_relative_to(root) for root in roots):
        raise ValueError('consumer outputs must be outside source trees/checkouts and supplied installation')
    return parent


class Run:
    def __init__(self, work, prefix):
        self.work, self.prefix = work, prefix
        self.commands = work / 'commands.jsonl'
        self.env = dict(os.environ)
        for name in ('PYTHONPATH', 'PYTHONHOME', 'LD_PRELOAD', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS'):
            self.env.pop(name, None)
        self.env.update(CUGEO_RASTER_PREFIX=str(prefix), CARGO_TARGET_DIR=str(work/'target'),
                        CUGEO_RASTER_LIBRARY=str(prefix/'lib/libcugeo_raster.so'),
                        CUGEO_PROJ_LIBRARY=str(prefix/'lib/libcugeo_proj.so'),
                        CUGEO_RASTER_EXAMPLE_LIBRARY=str(prefix/'lib/libcugeo_raster_example.so'),
                        CUGEO_RASTER_EXAMPLE_ABI=str(prefix/'include/cugeo/raster/example_abi.rs'),
                        LD_LIBRARY_PATH=str(prefix/'lib'), LD_BIND_NOW='1', PYTHONDONTWRITEBYTECODE='1')

    def run(self, args, label, *, env=None, reject=False, cwd=None):
        args = list(map(str,args))
        result = subprocess.run(args, cwd=cwd or self.work, env=self.env if env is None else env,
                                text=True, capture_output=True)
        (self.work/f'{label}.stdout').write_text(result.stdout)
        (self.work/f'{label}.stderr').write_text(result.stderr)
        with self.commands.open('a') as stream:
            stream.write(json.dumps({'command':args,'cwd':str(cwd or self.work),'returncode':result.returncode})+'\n')
        if (result.returncode == 0) == reject:
            raise RuntimeError(f'{label}: unexpected exit {result.returncode}; see {self.work}')
        return result

    def compile(self, compiler, standard, source, output, *extra):
        return self.run([compiler,f'-std={standard}','-Wall','-Wextra','-Werror','-pedantic',
                         '-I'+str(self.prefix/'include'),source,*extra,
                         '-L'+str(self.prefix/'lib'),'-lcugeo_raster_example','-lcugeo_raster',
                         '-Wl,-rpath,'+str(self.prefix/'lib'),'-o',output], 'compile-'+output.name)

    def python_consumer(self, label, *, script=None, env=None, order='core-first', reject=False):
        report = self.work/(label+'.json')
        result = self.run([self.prefix/'bin/python', '-I', script or self.consumer_script, report,
                           self.selection, self.work/'fixtures/product.SAFE', self.work/'fixtures/generic.tif',
                           self.prefix, order], label, env=python_environment(self.prefix) if env is None else env,
                          reject=reject)
        if reject:
            return result
        return validate_python_report(report, self.c_layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix',type=Path,required=True)
    parser.add_argument('--selection',choices=('standard','core-only'),required=True)
    parser.add_argument('--sentinel-fixture',type=Path,required=True)
    parser.add_argument('--tiff-fixture',type=Path,required=True)
    parser.add_argument('--negative-controls',action='store_true')
    parser.add_argument('--staged-work',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    if args.staged_work is None:
        prefix = args.prefix.resolve(strict=True)
        if not args.tiff_fixture.is_file():
            parser.error('missing generic TIFF fixture; materialize the pinned input described in tests/data/README.md')
        if not args.sentinel_fixture.is_dir():
            parser.error('missing Sentinel fixture directory')
        output_root = os.environ.get('CUGEO_RASTER_EXTENSION_CONSUMER_ROOT')
        if output_root is None:
            for name in ('TMPDIR', 'TEMP', 'TMP'):
                if os.environ.get(name):
                    validate_output_parent(Path(os.environ[name]), source, prefix)
            output_root = tempfile.gettempdir()
        output_root = validate_output_parent(Path(output_root), source, prefix)
        output_root.mkdir(parents=True,exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='consumer-',dir=output_root))
        shutil.copytree(source,work/'source',ignore=shutil.ignore_patterns('__pycache__','target'))
        forwarded = ['--prefix',str(prefix),'--selection',args.selection,
                     '--sentinel-fixture',str(args.sentinel_fixture.resolve(strict=True)),
                     '--tiff-fixture',str(args.tiff_fixture.resolve(strict=True)),
                     '--staged-work',str(work)]
        if args.negative_controls: forwarded += ['--negative-controls']
        os.execv(sys.executable,[sys.executable,str(work/'source/validate.py'),*forwarded])
    work = validate_output_parent(args.staged_work.resolve(strict=True), source, args.prefix)
    prefix = work/'install'
    shutil.copytree(args.prefix,prefix,symlinks=True)
    for item in ('include/cugeo/raster/raster.h','lib/libcugeo_raster.so','lib/libcugeo_proj.so','bin/python'):
        if not (prefix/item).is_file(): raise ValueError(f'missing installed prerequisite: {item}')
    for item in ('lib/libcugeo_raster.so','lib/libcugeo_proj.so'):
        if not (prefix/item).resolve().is_relative_to(prefix): raise ValueError('foreign native artifact')
        validate_artifact(prefix/item,digest(args.prefix/item))
    fixture = work/'fixtures'
    fixture.mkdir()
    shutil.copytree(args.sentinel_fixture,fixture/'product.SAFE')
    shutil.copy2(args.tiff_fixture,fixture/'generic.tif')
    run = Run(work,prefix)
    run.selection = args.selection
    run.input_prefix = args.prefix
    headers = prefix/'include/cugeo/raster'
    for name in ('example.h','example.hpp'):
        shutil.copy2(source/'include/cugeo/raster'/name,headers/name)
    shutil.copy2(source/'native/src/abi.rs',headers/'example_abi.rs')
    manifest = source/'native/Cargo.toml'
    if manifest.exists():
        raise ValueError('source bundle contains a generated build manifest')
    shutil.copy2(source/'native/Cargo.toml.in',manifest)
    metadata = json.loads(run.run(['cargo','metadata','--no-deps','--offline','--format-version','1',
                           '--manifest-path',source/'native/Cargo.toml'], 'rust-metadata').stdout)
    if len(metadata['packages']) != 1 or metadata['packages'][0]['dependencies']:
        raise ValueError('example embeds a core crate or undeclared dependency')
    if not any(target['kind'] == ['cdylib'] for target in metadata['packages'][0]['targets']):
        raise ValueError('example is not a separate cdylib consumer')
    run.run(['cargo','build','--locked','--release','--manifest-path',source/'native/Cargo.toml'], 'rust-cdylib')
    library = prefix/'lib/libcugeo_raster_example.so'
    shutil.copy2(work/'target/release/libcugeo_raster_example.so',library)
    site = Path(run.run([prefix/'bin/python','-I','-c','import sysconfig; print(sysconfig.get_path("purelib"))'], 'python-site').stdout.strip())
    if not site.resolve().is_relative_to(prefix): raise ValueError('Python environment escaped installation')
    for module, library_name in (('raster','libcugeo_raster.so'),('proj','libcugeo_proj.so')):
        validate_artifact(site/'cugeo'/module/library_name,digest(prefix/'lib'/library_name))
    shutil.copy2(source/'cugeo_raster_example.py',site/'cugeo_raster_example.py')
    installed_consumers = prefix/'share/cugeo-raster-example'
    shutil.copytree(source/'consumers',installed_consumers)
    c = installed_consumers/'native.c'
    cpp = installed_consumers/'native.cpp'
    binaries = {name:work/name for name in ('c','cpp','rust')}
    run.compile(os.environ.get('CC','cc'),'c11',c,binaries['c'])
    run.compile(os.environ.get('CXX','c++'),'c++20',cpp,binaries['cpp'])
    run.run(['rustc','--edition=2021',installed_consumers/'native.rs','-L','native='+str(prefix/'lib'),
             '-C','link-arg=-Wl,-rpath,'+str(prefix/'lib'),'-o',binaries['rust']], 'compile-rust')
    import probes
    probes.write(work)
    run.compile(os.environ.get('CC','cc'),'c11',work/'layout.c',work/'layout-c')
    run.run(['rustc','--edition=2021',work/'layout.rs','-L','native='+str(prefix/'lib'),
             '-o',work/'layout-rust'], 'compile-layout-rust')
    c_layout = probes.parse(run.run([work/'layout-c'],'layout-c').stdout)
    rust_layout = probes.parse(run.run([work/'layout-rust'],'layout-rust').stdout)
    if c_layout != rust_layout: raise ValueError('installed C/Rust layout mismatch')
    run.c_layout = c_layout
    run.consumer_script = installed_consumers/'native.py'
    run.site = site
    reports = {}
    for name,binary in binaries.items():
        report = work/f'{name}.json'
        arguments = [report,args.selection,fixture/'product.SAFE'] if name == 'rust' else [report]
        run.run([binary,*arguments],'consumer-'+name)
        reports[name] = validate_report(report,name)
    reports['python'] = run.python_consumer('consumer-python')
    python_orders = {'core-first': reports['python'],
                     'example-first': run.python_consumer('consumer-python-example-first', order='example-first')}
    ownership = probes.ownership(run, source, binaries['c'])
    needed = run.run(['readelf','-d',library], 'example-needed').stdout
    if 'Shared library: [libcugeo_raster.so]' not in needed: raise ValueError('example does not dynamically use core')
    if re.findall(r'\((?:RUNPATH|RPATH)\).*?\[([^]]*)\]',needed) != ['$ORIGIN']:
        raise ValueError('example loader path must refer only to its installed directory')
    exports = run.run(['nm','-D','--defined-only',library], 'example-exports').stdout.splitlines()
    if {line.split()[-1] for line in exports} != {'cugeo_raster_example_copy_shift_host'}:
        raise ValueError('example exports a core or unexpected interface')
    local_symbols = run.run(['nm','--defined-only','--demangle',library], 'example-static-symbols').stdout
    if 'cugeo_raster::' in local_symbols:
        raise ValueError('example contains an embedded core')
    undefined = run.run(['nm','-D','--undefined-only',library], 'example-core-imports').stdout
    required = {'cugeo_raster_layout_copy_host_v1','cugeo_raster_plan_create',
                'cugeo_raster_plan_release','cugeo_raster_warp_host'}
    if not all(name+'@' in undefined or name+'\n' in undefined for name in required):
        raise ValueError('missing actual public-core imports')
    linked = run.run(['ldd',library], 'example-resolved').stdout
    for name in ('libcugeo_raster.so','libcugeo_proj.so'):
        if str(prefix/'lib'/name) not in linked: raise ValueError('foreign or missing shared core dependency')
    for item in ('lib/libcugeo_raster.so','lib/libcugeo_proj.so'):
        validate_artifact(prefix/item,digest(args.prefix/item))
    negatives = []
    if args.negative_controls:
        import controls
        negatives = controls.check(run,source,binaries,reports)
        for name,binary in binaries.items():
            report = work/f'restored-{name}.json'
            arguments = [report,args.selection,fixture/'product.SAFE'] if name == 'rust' else [report]
            run.run([binary,*arguments],'restored-'+name)
            validate_report(report,name)
        run.python_consumer('restored-python')
    packet = {'selection':args.selection,'source':str(source),'input_prefix':str(args.prefix),'installed_prefix':str(prefix),
              'libraries':{name:digest(prefix/'lib'/name) for name in ('libcugeo_raster.so','libcugeo_proj.so','libcugeo_raster_example.so')},
              'source_sha256':{str(path.relative_to(source)):digest(path) for path in sorted(source.rglob('*')) if path.is_file() and '__pycache__' not in path.parts},
              'installed_headers_sha256':{str(path.relative_to(prefix)):digest(path) for path in sorted((prefix/'include/cugeo/raster').rglob('*')) if path.is_file()},
              'fixture_sha256':{str(path.relative_to(fixture)):digest(path) for path in sorted(fixture.rglob('*')) if path.is_file()},
              'reports':reports,'python_load_orders':python_orders,'ownership':ownership,
              'python_setup':{name:python_environment(prefix)[name] for name in (
                  'CUGEO_RASTER_LIBRARY','CUGEO_PROJ_LIBRARY','CUGEO_RASTER_EXAMPLE_LIBRARY','LD_LIBRARY_PATH')},
              'layout_checks':len(c_layout),'negative_controls':negatives,'commands':str(run.commands)}
    result = work/'result.json'
    result.write_text(json.dumps(packet,indent=2)+'\n')
    print(result,flush=True)


if __name__ == '__main__':
    main()
