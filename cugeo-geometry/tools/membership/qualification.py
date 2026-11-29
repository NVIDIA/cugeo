# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject live-reference imports, execution tools and linked engine payloads during Transform qualification."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

IMPORTS = frozenset(('shapely', 'geopandas', 'pyogrio', 'pyproj', 'reference', 'psycopg', 'psycopg2', 'asyncpg'))
TOOLS = ('psql', 'postgres', 'pg_ctl', 'initdb', 'pg_dump', 'pg_restore', 'geosop', 'docker', 'podman', 'ogr2ogr')


def guard():
    """Refuse reference modules already loaded or imported later, and attempts to execute reference tools."""
    def imported(name):
        return bool(set(name.split('.')) & IMPORTS)

    for name in sys.modules:
        if imported(name):
            raise RuntimeError(f'Transform qualification loaded forbidden reference module {name}')

    def audit(event, args):
        if event == 'import' and imported(args[0]):
            raise RuntimeError(f'Transform qualification forbids reference import {args[0]}')
        if event in ('subprocess.Popen', 'os.exec', 'os.posix_spawn', 'os.system'):
            command = args[0] if event == 'os.system' else args[1]
            words = shlex.split(os.fsdecode(command)) if isinstance(command, (str, bytes)) else list(command)
            if words and Path(os.fsdecode(words[0])).name in ('sh', 'bash') and '-c' in words:
                words = shlex.split(os.fsdecode(words[words.index('-c') + 1]))
            for word in words:
                name = Path(os.fsdecode(word)).name
                if name in TOOLS or name == 'reference.py' or name.endswith(('_reference.py', '_oracle.py')):
                    raise RuntimeError(f'Transform qualification forbids reference execution {name}')
    sys.addaudithook(audit)


def binary_identity(path):
    """Record ELF closure and defined symbols; refuse missing libraries or reference-engine payloads."""
    path = Path(path).resolve(strict=True)
    linked = subprocess.run(['ldd', str(path)], capture_output=True, text=True, check=True).stdout
    symbols = subprocess.run(['nm', '-C', '--defined-only', str(path)], capture_output=True, text=True, check=True).stdout
    if not symbols.strip():
        raise RuntimeError(f'Transform qualification cannot inspect defined symbols in {path}')
    if 'not found' in linked or re.search(r'\blib(?:geos|postgis|lwgeom)[\w.-]*', linked, re.I):
        raise RuntimeError(f'Transform qualification has an invalid native closure: {linked}')
    if re.search(r'\b(?:GEOS[A-Z]|geos::|LWGEOM_|lwgeom_|cugeo_geometry_execution::postgis::(?:client|device)::|tokio_postgres::)', symbols):
        raise RuntimeError(f'Transform qualification has reference-engine symbols in {path}')
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'ldd': linked,
            'defined_symbols_sha256': hashlib.sha256(symbols.encode()).hexdigest()}


def native_artifacts(build):
    """The selected native paths and projection digest from the normal build identity."""
    from membership.tables import NATIVE_TRANSFORM
    tree = Path(build) / 'cugeo-geometry-cudf-build'
    identity = json.loads((tree / 'cugeo-geometry-cudf-build-identity.json').read_text())
    properties = {item['key']: item['value'] for component in identity['components']
                  if component['name'] == 'architecture' for item in component['properties']}
    if properties['option.with_cugeo_proj'] != 'ON':
        raise RuntimeError('Transform qualification requires native projection capability')
    paths = (tree / NATIVE_TRANSFORM, tree / 'libcugeo_geometry_cudf.so',
             tree.parent / 'cugeo-geometry-cuda-sdk/lib/libcugeo_geometry_cuda.so', Path(properties['cugeo_proj.library.realpath']))
    return paths, properties['cugeo_proj.library.sha256']


def native_identity(build):
    """Check the selected CUDA Transform executable, backend, SDK and installed projection artifact."""
    paths, projection_sha256 = native_artifacts(build)
    records = [binary_identity(path) for path in paths]
    if records[-1]['sha256'] != projection_sha256:
        raise RuntimeError('Transform qualification projection artifact differs from native identity')
    return records


def archived_identity(build, path):
    """Require a complete successful native check of the currently selected artifacts; read no device state."""
    record = json.loads(Path(path).read_text())
    try:
        paths, projection_sha256 = native_artifacts(build)
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    artifacts = record.get('artifacts') if isinstance(record, dict) else None
    if not isinstance(artifacts, list) or len(artifacts) != len(paths) or 'refusal' in record:
        raise ValueError(f'Transform qualification lacks checked native evidence in {path}')
    for artifact, selected in zip(artifacts, paths):
        selected = selected.resolve(strict=True)
        if (not isinstance(artifact, dict) or artifact.get('path') != str(selected)
                or artifact.get('sha256') != hashlib.sha256(selected.read_bytes()).hexdigest()
                or not isinstance(artifact.get('ldd'), str) or not artifact['ldd'].strip()
                or not isinstance(artifact.get('defined_symbols_sha256'), str)
                or not re.fullmatch('[0-9a-f]{64}', artifact['defined_symbols_sha256'])):
            raise ValueError(f'Transform qualification has incomplete or mismatched native evidence in {path}')
    if artifacts[-1]['sha256'] != projection_sha256:
        raise ValueError('Transform qualification projection artifact differs from native identity')
    return record


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    guard()
    target = Path(sys.argv[2])
    try:
        result = {'artifacts': native_identity(sys.argv[1])}
    except Exception as error:
        target.write_text(json.dumps({'refusal': f'{type(error).__name__}: {error}'}) + '\n')
        raise
    target.write_text(json.dumps(result) + '\n')
    print(json.dumps(result))
