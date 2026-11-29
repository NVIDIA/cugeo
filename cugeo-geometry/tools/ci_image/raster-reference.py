#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provision an isolated reference, or check its receipt at the CI adapter."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def native(config):
    observed = {p: run('dpkg-query', '-W', '-f=${Version}', p) for p in config['native_packages']}
    if observed != config['native_packages'] or run('/usr/bin/gdal-config', '--version') != config['gdal']:
        raise SystemExit('reference native package versions differ from the accepted baseline')
    cli_package = run('dpkg-query', '-W', '-f=${Version}', 'gdal-bin')
    if (cli_package != observed['libgdal-dev']
            or not run('/usr/bin/gdal_translate', '--version').startswith(f"GDAL {config['gdal']},")):
        raise SystemExit('reference GDAL command-line oracle differs from the accepted baseline')
    if run('gcc-13', '-dumpfullversion') != config['compiler'] or run('g++-13', '-dumpfullversion') != config['compiler']:
        raise SystemExit('reference compiler differs from the accepted baseline')
    return observed | {'gdal-bin': cli_package}


def definition(config_path, contract_path):
    paths = {'checker': Path(__file__), 'config': config_path, 'contract': contract_path,
             'requirements': Path(__file__).with_name('raster-reference-requirements.txt')}
    return {name: sha(path) for name, path in paths.items()}


def check(config, prefix, inputs, initial=False):
    import numpy as np
    import rasterio
    import rasterio._env
    from affine import Affine
    from rasterio.io import MemoryFile

    if list(sys.version_info[:3]) != config['python'] or Path(sys.prefix).resolve() != prefix:
        raise SystemExit('reference Python ABI/prefix differs')
    versions = {n: importlib.metadata.version(n) for n in config['packages']}
    installed = {d.metadata['Name'].lower().replace('_', '-') for d in importlib.metadata.distributions()}
    if installed != {n.lower().replace('_', '-') for n in config['packages']}:
        raise SystemExit('reference dependency closure differs')
    if versions != config['packages'] or rasterio.__gdal_version__ != config['gdal'] or rasterio.__proj_version__ != config['proj']:
        raise SystemExit('reference Python/GDAL/PROJ versions differ')
    distributions = {}
    for name in versions:
        dist = importlib.metadata.distribution(name)
        if not Path(dist.locate_file('')).resolve().is_relative_to(prefix):
            raise SystemExit('reference dependency escaped its private prefix')
        files = {}
        for relative in dist.files or []:
            path = Path(dist.locate_file(relative)).resolve()
            if not path.is_relative_to(prefix) or not path.is_file():
                raise SystemExit('reference dependency file escaped or is missing')
            files[str(relative)] = sha(path)
        if not files:
            raise SystemExit('reference dependency has no recorded payload')
        distributions[name] = files
    data = prefix / 'share/proj'
    if os.environ.get('PROJ_NETWORK') != 'OFF' or Path(os.environ.get('PROJ_DATA', '')).resolve() != data:
        raise SystemExit('reference projection environment is not pinned/offline')
    paths = [str(Path(p).resolve()) for p in rasterio._env.get_proj_data_search_paths()]
    if paths != [str(data)] or sha(data / 'proj.db') != config['proj_db_sha256']:
        raise SystemExit('reference projection search path/database differs')
    data_inventory = inventory(data)
    if data_inventory != json.loads((prefix / 'proj-data-hashes.json').read_text()):
        raise SystemExit('reference projection data inventory changed')
    with sqlite3.connect(f'file:{data / "proj.db"}?mode=ro', uri=True) as database:
        db_metadata = dict(database.execute('select key,value from metadata'))
    a = np.array([[[0, 1], [128, 255]]], dtype=np.uint8)
    with MemoryFile() as memory:
        with memory.open(driver='GTiff', width=2, height=2, count=1, dtype='uint8',
                         crs='EPSG:4326', transform=Affine(1, 0, 10, 0, -1, 20)) as d:
            d.write(a)
            d.write_mask(np.array([[255, 0], [255, 255]], dtype=np.uint8))
        with memory.open() as d:
            if not np.array_equal(d.read(), a) or not np.array_equal(d.dataset_mask(), [[255, 0], [255, 255]]) or d.crs.to_epsg() != 4326:
                raise SystemExit('reference pixel/mask/CRS smoke failed')
    libraries = sorted({Path(line.split()[-1]).resolve() for line in Path('/proc/self/maps').read_text().splitlines()
                        if len(line.split()) >= 6 and line.split()[-1].startswith('/')
                        and any(x in Path(line.split()[-1]).name for x in ('libgdal', 'libproj', 'libtiff', 'libgeotiff'))})
    if not all(any(p.name.startswith(n) for p in libraries) for n in ('libgdal', 'libproj', 'libtiff', 'libgeotiff')):
        raise SystemExit('reference native libraries were not observed')
    provenance_path = prefix / 'build-provenance.json'
    provenance = json.loads(provenance_path.read_text())
    if (provenance['source'] != config['source'] or provenance['inputs'] != inputs
            or provenance['requirements_sha256'] != inputs['requirements']
            or provenance['source_build_log_sha256'] != sha(prefix / 'source-build.log')):
        raise SystemExit('reference source build provenance differs')
    receipt = {'python': sys.version, 'executable': sys.executable, 'machine': platform.machine(),
               'python_sha256': sha(Path(sys.executable).resolve()), 'inputs': inputs,
               'build_provenance_sha256': sha(provenance_path),
               'bootstrap': {name: sha(Path(np.__file__).parents[1] / name) for name in
                             ('_cugeo_raster_reference.py', '_cugeo_raster_reference.pth')},
               'versions': versions, 'native_packages': native(config), 'distributions': distributions,
               'gdal_translate_sha256': sha(Path('/usr/bin/gdal_translate')),
               'libraries': {str(p): sha(p) for p in libraries}, 'proj_paths': paths,
               'proj_inventory': data_inventory, 'proj_metadata': db_metadata}
    baseline = prefix / 'reference-build.json'
    if not initial:
        expected = json.loads(baseline.read_text())
        if receipt != expected:
            raise SystemExit('reference runtime identity differs from its image build receipt')
    print(json.dumps(receipt, indent=2))


def install(config, prefix, requirements, config_path, contract_path):
    native(config)
    if sha(requirements) != definition(config_path, contract_path)['requirements']:
        raise SystemExit('reference requirements differ from the image definition')
    if list(sys.version_info[:3]) != config['python']:
        raise SystemExit('image base Python differs from the verified baseline')
    subprocess.run(['uv', 'venv', '--python', '/usr/bin/python3', str(prefix)], check=True)
    python = str(prefix / 'bin/python')
    subprocess.run(['uv', 'pip', 'install', '--python', python, '--no-deps', '--only-binary', ':all:',
                    '--require-hashes', '-r', str(requirements)], check=True)
    source = prefix / 'rasterio-source.txt'
    source.write_text('rasterio @ ' + config['source']['url'] + ' --hash=sha256:' + config['source']['sha256'] + '\n')
    env = dict(os.environ, GDAL_CONFIG='/usr/bin/gdal-config', CC='gcc-13', CXX='g++-13')
    command = ['uv', '--no-cache', '--verbose', 'pip', 'install', '--python', python,
               '--no-deps', '--no-build-isolation', '--no-binary', 'rasterio',
               '--require-hashes', '-r', str(source)]
    log = prefix / 'source-build.log'
    with log.open('w') as output:
        completed = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
    if completed.returncode:
        sys.stderr.write(log.read_text())
        raise SystemExit(completed.returncode)
    subprocess.run(['uv', 'pip', 'check', '--python', python], check=True)
    data = prefix / 'share/proj'
    shutil.copytree('/usr/share/proj', data)
    if sha(data / 'proj.db') != config['proj_db_sha256']:
        raise SystemExit('image projection database differs from the accepted baseline')
    (prefix / 'proj-data-hashes.json').write_text(json.dumps(inventory(data), indent=2) + '\n')
    site = Path(run(python, '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'))
    if not site.resolve().is_relative_to(prefix):
        raise SystemExit('reference site directory escaped')
    (site / '_cugeo_raster_reference.py').write_text(
        'import os\nfrom pathlib import Path\n'
        'data = str(Path(__file__).resolve().parents[3] / "share/proj")\n'
        'os.environ["PROJ_NETWORK"] = "OFF"\n'
        'os.environ["PROJ_DATA"] = data\n'
        'os.environ["PROJ_LIB"] = data\n'
        'os.environ["PROJ_USER_WRITABLE_DIRECTORY"] = data\n')
    (site / '_cugeo_raster_reference.pth').write_text('import _cugeo_raster_reference\n')
    provenance = {'source': config['source'], 'requirements_sha256': sha(requirements),
                  'inputs': definition(config_path, contract_path), 'command': command,
                  'source_build_log_sha256': sha(log),
                  'command_environment': {k: env.get(k) for k in ('GDAL_CONFIG', 'CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS')},
                  'compiler': run('gcc-13', '--version'), 'uv': run('uv', '--version')}
    (prefix / 'build-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    command = [python, '-I', __file__, 'build-check', str(config_path), str(prefix), str(contract_path)]
    receipt = run(*command)
    (prefix / 'reference-build.json').write_text(receipt + '\n')


if __name__ == '__main__':
    mode, config_path, prefix, *rest = sys.argv[1:]
    config_path, prefix = Path(config_path).resolve(), Path(prefix).resolve()
    config = json.loads(config_path.read_text())
    if not rest or sha(Path(rest[-1])) != config['qualification_contract_sha256']:
        raise SystemExit('reference configuration does not match its qualification contract')
    if mode == 'install' and len(rest) == 2:
        install(config, prefix, Path(rest[0]).resolve(), config_path, Path(rest[1]).resolve())
    elif mode in ('check', 'build-check') and len(rest) == 1:
        check(config, prefix, definition(config_path, Path(rest[0]).resolve()), initial=mode == 'build-check')
    else:
        raise SystemExit('usage: raster-reference.py install|check CONFIG PREFIX [REQUIREMENTS] CONTRACT')
