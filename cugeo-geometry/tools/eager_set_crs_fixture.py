#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check/load externally captured eager set_crs observations without reference execution.

oracle_manifest verifies hashes and provenance. This check additionally requires
complete cases, matching authored inputs and the selected container versions.
Native SRID answers remain in tests/fixtures/srid-label/manifest.json.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'tests/fixtures/eager-set-crs'
INPUTS = ('tests/fixtures/eager-files/points.json',
          'tests/fixtures/eager-files/polygonal.parquet',
          'tests/fixtures/eager-files/manifest.json')
import oracle_manifest


def scenarios():
    operations = [
        ('assign', None, {}, {'epsg': 3857}),
        ('override', 'EPSG:4326', {}, {'crs': 'EPSG:3857', 'allow_override': True}),
        ('clear', 'EPSG:4326', {}, {'allow_override': True}),
        ('equal', 'EPSG:4326', {}, {'crs': 'EPSG:4326'}),
        ('unknown', None, {}, {}),
        ('empty', None, {'positions': []}, {'epsg': 4326}),
        ('all_null', None, {'all_null': True}, {'epsg': 3857}),
        ('precedence', None, {}, {'crs': 'EPSG:3857', 'epsg': 'invalid'}),
        ('conflict', 'EPSG:4326', {}, {'epsg': 3857}),
        ('clear_conflict', 'EPSG:4326', {}, {}),
        ('bad_target', 'EPSG:4326', {}, {'crs': 'not-a-crs'}),
        ('false_target', None, {}, {'crs': '', 'epsg': 4326}),
    ]
    return [dict(id=f'{family}-{name}-{kind}-{inplace}', family=family, source=source,
                 kind=kind, inplace=inplace, options=options, **shape)
            for family in ('point', 'polygonal')
            for name, source, shape, options in operations
            for kind in ('frame', 'series') for inplace in (False, True)]


def inputs():
    import pyarrow.parquet as pq

    directory = ROOT / 'tests/fixtures/eager-files'
    manifest = json.loads((directory / 'manifest.json').read_bytes())
    oracle_manifest.check_identity(manifest['reference'])
    for name in ('points.json', 'polygonal.parquet'):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != manifest['sha256'][name]:
            raise ValueError(f'stored set_crs input differs: {name}')
    polygons = pq.read_table(directory / 'polygonal.parquet').to_pylist()
    points = json.loads((directory / 'points.json').read_bytes())
    point_rows = [dict(payload=row['id'], name=row['name'], sample=row['wkb'],
                       footprint=polygons[i]['footprint'].hex()) for i, row in enumerate(points)]
    polygon_rows = [{name: value.hex() if isinstance(value, bytes) else value
                     for name, value in row.items()} for row in polygons]
    return {family: [dict(row, label=row['payload'] % 3) for row in model]
            for family, model in (('point', point_rows), ('polygonal', polygon_rows))}


def load(directory=DIRECTORY):
    manifest = json.loads((directory / 'manifest.json').read_text())
    def identity(value):
        if (oracle_manifest._identity(value) or value.get('geopandas') != '1.1.4'
                or value.get('pandas') != '3.0.3'):
            raise ValueError('unrecognized stored container reference')
    oracle_manifest.check(directory, manifest, identity=identity, inputs=INPUTS)
    saved = json.loads((directory / 'answers.json').read_text())
    if saved['inputs'] != inputs() or [case['case'] for case in saved['cases']] != scenarios():
        raise ValueError('stored set_crs corpus differs')
    for case in saved['cases']:
        for key in ('before', 'receiver', 'parent', 'alias', 'sibling'):
            case[key] = saved['snapshots'][case[key]]
        if 'result' in case['outcome']:
            case['outcome']['result'] = saved['snapshots'][case['outcome']['result']]
    return saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check',))
    parser.parse_args()
    saved = load()
    print(f"stored set_crs: {len(saved['cases'])} cases checked offline")
