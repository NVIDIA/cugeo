#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import sealed external PostGIS distance answers and capture pinned containers.

Owns the JSON, SQL and PostGIS answer files under tests/fixtures/eager-distance.
Generate imports a sealed external capture and runs the selected container
Python. Check ties stored SQL occurrences to WKB and checks occurrence maps
against the exact Point model.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import eager_intersects_fixture as alignment
import manifest_cases
import oracle_manifest
from geometry_makevalid_oracle import decode

DIRECTORY = alignment.ROOT / 'tests/fixtures/eager-distance'


def profiles():
    # Profiles without a family override exercise the full geometry matrix.
    fields = ('name', 'left', 'right', 'dtype', 'names')
    shared = [{key: profile[key] for key in fields} for profile in alignment.profiles()
              if 'families' not in profile]
    return [*shared, dict(name='geographic-unequal', left=[1, 2], right=[2, 3],
                          dtype='int64', names=['row', 'row'], crs='EPSG:4326'),
            dict(name='geographic-unequal-lengths', left=[1, 2], right=[2],
                 dtype='int64', names=['row', 'row'], crs='EPSG:4326')]


def manifest_sets():
    return {DIRECTORY: {'cases': [p['name'] for p in profiles()]}}


def point_value(i):
    return (0., 0.) if i % 2 == 0 else (3., 4.)


def point_wkb(i):
    return struct.pack('<BIdd', 1, 1, *point_value(i))


def capture(directory):
    import warnings
    import geopandas as gpd
    import pandas as pd
    import shapely

    if (gpd.__version__, pd.__version__, shapely.__version__) != ('1.1.4', '3.0.3', '2.1.2'):
        raise ValueError('capture requires pinned GeoPandas/pandas/Shapely')
    inputs = json.loads((directory / 'inputs.json').read_text())
    geometry = {name: {side: [None if wkt is None else shapely.to_wkb(shapely.from_wkt(wkt)).hex()
                             for wkt in case[side]] for side in ('left', 'right')}
                for name, case in inputs.items()}
    cases = []
    for profile, align in itertools.product(profiles(), alignment.ALIGNS):
        operands = [gpd.GeoSeries.from_wkb([point_wkb(i) for i in range(len(profile[side]))],
                    index=pd.Index(profile[side], dtype=profile['dtype'], name=profile['names'][n]),
                    crs=profile.get('crs'))
                    for n, side in enumerate(('left', 'right'))]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = operands[0].distance(operands[1], align=align)
            except ValueError:
                outcome = {'error': 'ValueError'}
            else:
                a, b = [pd.Series(range(len(s)), index=s.index, dtype='Int64') for s in operands]
                if align is not False and not a.index.equals(b.index):
                    a, b = a.align(b)
                outcome = dict(pairs=[[None if pd.isna(i) else int(i), None if pd.isna(j) else int(j)]
                                      for i, j in zip(a, b)],
                    values=[None if pd.isna(v) else v for v in result], name=result.name,
                    dtype=str(result.dtype), index=result.index.tolist(), index_dtype=str(result.index.dtype),
                    index_name=result.index.name, index_type=type(result.index).__name__)
        cases.append(dict(profile=profile, align=align, outcome=outcome,
                          warnings=[dict(category=type(w.message).__name__, message=str(w.message)) for w in caught]))
    artifacts = {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                 for name, module in tuple(sys.modules.items())
                 if name.split('.')[0] in ('geopandas', 'pandas', 'shapely')
                 and getattr(module, '__file__', None) and Path(module.__file__).is_file()}
    for line in Path('/proc/self/maps').read_text().splitlines():
        path = Path(line.split()[-1])
        if path.is_absolute() and 'libgeos' in path.name and path.is_file():
            artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(geometry=geometry, cases=cases,
                reference=dict(geopandas=gpd.__version__, pandas=pd.__version__, shapely=shapely.__version__,
                               geos=shapely.geos_version_string, artifacts=artifacts))


def wkb_sequence(value):
    if value is None:
        return None

    def geometry(tree):
        family, axes, srid, points = tree
        if axes or srid or family not in (1, 3, 6):
            raise ValueError('expected unlabelled XY Point/polygonal WKB')
        name = {1: 'POINT', 3: 'POLYGON', 6: 'MULTIPOLYGON'}[family]
        if family == 1:
            empty = all(math.isnan(struct.unpack('>d', bytes.fromhex(v))[0]) for v in points)
            body = ''.join(points)
        elif family == 3:
            empty = not points
            body = ','.join('(' + ','.join(''.join(p) for p in ring) + ')' for ring in points)
        else:
            if any(child[0] != 3 for child in points):
                raise ValueError('expected Polygon members')
            empty = not points
            body = ','.join(geometry(child).removeprefix('POLYGON') for child in points)
        return name + ('EMPTY' if empty else '(' + body + ')')
    return geometry(decode(value))


def check_input_rows(directory, source, geometry):
    def sequence(wkt):
        if wkt is None:
            return None
        return ''.join(re.sub(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?',
                              lambda m: struct.pack('>d', float(m[0])).hex(), wkt.upper()).split())

    expected = []
    for name, case in source.items():
        for ordinal, pair in enumerate(case['pairs']):
            values = []
            for side, position in zip(('left', 'right'), pair):
                wkt = None if position is None else case[side][position]
                wkb = None if position is None else geometry[name][side][position]
                if sequence(wkt) != wkb_sequence(wkb):
                    raise ValueError('consumed WKB differs from input geometry')
                values.append(wkt)
            expected.append((name, ordinal, *values))
    sql = (directory / 'queries.sql').read_text()
    header, marker, rest = sql.partition(' AS (VALUES\n')
    rows, end, _ = rest.partition('\n), paired AS (')
    if header != 'WITH inputs(profile,ordinal,lw,rw)' or not marker or not end:
        raise ValueError('unrecognized SQL input relation')
    literal = r"(?:NULL|'(?:[^']|'')*')"
    row = re.compile(r"\(('(?:[^']|'')*'),(\d+),(" + literal + '),(' + literal + r")\),?")
    captured = []
    def text(value):
        return None if value == 'NULL' else value[1:-1].replace("''", "'")
    for line in rows.splitlines():
        match = row.fullmatch(line)
        if match is None:
            raise ValueError('unrecognized SQL input row')
        name, ordinal, left, right = match.groups()
        captured.append((text(name), int(ordinal), text(left), text(right)))
    if not expected or sorted(captured, key=lambda r: r[:2]) != sorted(expected, key=lambda r: r[:2]):
        raise ValueError('SQL input occurrences differ from consumed inputs')


def load(directory=None):
    directory = DIRECTORY if directory is None else directory
    manifest = json.loads((directory / 'manifest.json').read_text())
    oracle_manifest.check(directory, manifest)
    container = manifest['container_reference']
    if (oracle_manifest._identity(container) or container.get('geopandas') != '1.1.4'
            or container.get('pandas') != '3.0.3'):
        raise ValueError('unrecognized container reference')
    receipt = json.loads((directory / 'receipt.json').read_text())
    oracle_manifest.check_pin(receipt['observed'])
    if receipt['reference_build'] != manifest['reference']['build']:
        raise ValueError('different PostGIS capture build')
    for name, digest in receipt['sha256'].items():
        if oracle_manifest.digest((directory / name).read_bytes()) != digest:
            raise ValueError('external capture differs')
    source = json.loads((directory / 'inputs.json').read_text())
    geometry = json.loads((directory / 'geometry.json').read_text())
    check_input_rows(directory, source, geometry)
    rows = [json.loads(line) for line in (directory / 'postgis-values.jsonl').read_text().splitlines()]
    expected = [(name, i) for name in sorted(source) for i in range(len(source[name]['pairs']))]
    if [(r['profile'], r['ordinal']) for r in rows] != expected or len(rows) != receipt['rows']:
        raise ValueError('incomplete PostGIS pairs')
    for row in rows:
        if row['value'] is not None and struct.pack('>d', row['value']).hex() != row['binary64']:
            raise ValueError('PostGIS binary64 differs')
    saved = json.loads((directory / 'containers.json').read_text())
    if manifest_cases.problems(manifest, manifest_sets()[DIRECTORY]):
        raise ValueError('incomplete distance profiles')
    if [(c['profile'], c['align']) for c in saved] != list(itertools.product(profiles(), alignment.ALIGNS)):
        raise ValueError('incomplete container observations')
    for case in saved:
        profile, align, outcome = case['profile'], case['align'], case['outcome']
        if align is False and len(profile['left']) != len(profile['right']):
            if outcome != {'error': 'ValueError'}:
                raise ValueError('missing length error')
        else:
            pairs = alignment.occurrence_pairs(profile, align)
            values = [None if i is None or j is None else (0. if i % 2 == j % 2 else 5.) for i, j in pairs]
            if outcome['pairs'] != pairs or outcome['values'] != values:
                raise ValueError('distance values or pairing differ from exact Point model')
    return dict(inputs=source, rows=rows, geometry=geometry,
                containers=saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'capture', 'check'))
    parser.add_argument('--sealed', type=Path)
    parser.add_argument('--python')
    args = parser.parse_args()
    if args.mode == 'capture':
        print(json.dumps(capture(args.sealed)))
    elif args.mode == 'generate':
        if args.sealed is None or not args.python:
            parser.error('generate requires --sealed and --python')
        receipt = json.loads((args.sealed / 'receipt.json').read_text())
        oracle_manifest.check_pin(receipt['observed'])
        for name, digest in receipt['sha256'].items():
            if oracle_manifest.digest((args.sealed / name).read_bytes()) != digest:
                raise ValueError('external capture hash differs')
        captured = json.loads(subprocess.run(['uv', 'run', '--no-project', '--python', args.python, 'python',
            __file__, 'capture', '--sealed', str(args.sealed)], capture_output=True, text=True, check=True).stdout)
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        for name in receipt['sha256']:
            shutil.copyfile(args.sealed / name, DIRECTORY / name)
        fields = ('reference_build', 'recipe_sha256', 'observed', 'rows', 'sha256')
        (DIRECTORY / 'receipt.json').write_text(json.dumps({key: receipt[key] for key in fields}, indent=2) + '\n')
        for name in ('geometry', 'containers'):
            (DIRECTORY / f'{name}.json').write_text(json.dumps(captured['cases' if name == 'containers' else name], indent=2) + '\n')
        identity = {key: receipt['observed'][key] for key in oracle_manifest.OBSERVED}
        identity.update(pin_image=oracle_manifest.PIN['image'], build=receipt['reference_build'], initdb=oracle_manifest.INITDB_ARGS)
        manifest = dict(generator='tools/eager_distance_fixture.py', reference=identity,
                        container_reference=captured['reference'], cases=manifest_sets()[DIRECTORY]['cases'])
        (DIRECTORY / 'manifest.json').write_bytes(oracle_manifest.seal(DIRECTORY, manifest))
        print(f"captured {len(load()['rows'])} stored PostGIS values")
    else:
        print(f"checked {len(load()['rows'])} stored PostGIS values")


if __name__ == '__main__':
    main()
