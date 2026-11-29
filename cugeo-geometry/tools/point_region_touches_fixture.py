#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check or regenerate Point/polygonal Touches cases from stored PostGIS EWKB.

The capture preserves raw answers. The shared Point/Region model grades the
topology results using exact rational arithmetic over the decoded ordinates.
Check and generate read only local inputs.
"""
import argparse
import json
import math
from pathlib import Path
import struct

from geometry_makevalid_oracle import decode
import manifest_cases
import oracle_manifest as oracle
import point_region_exact_fixture as model


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'backends/cuda/tests/preparation/fixtures/point-region-touches'
PREDICATES = (
    ('intersects', model.INTERSECTS), ('contains', model.CONTAINS),
    ('within', model.WITHIN), ('covers', model.COVERS),
    ('coveredby', model.COVERED_BY), ('touches', model.TOUCHES),
)
COLUMNS = tuple(name + suffix for name, _ in PREDICATES for suffix in ('', '_reverse'))


def coordinates(bits):
    return struct.unpack('>dd', bytes.fromhex(''.join(bits)))


def grade(row, observed):
    point, region = (decode(row[key]) for key in ('point_ewkb', 'region_ewkb'))
    if point is None or region is None:
        return '-' * len(observed), None
    assert point[:3] == [1, 0, 0] and region[:3] in ([1, 0, 0], [3, 0, 0], [6, 0, 0])
    if region[0] == 1:
        return observed, None
    point = coordinates(point[3])
    polygons = [region] if region[0] == 3 else region[3]
    assert all(polygon[:3] == [3, 0, 0] for polygon in polygons)
    parts = [[list(map(coordinates, ring)) for ring in polygon[3]]
             for polygon in polygons if polygon[3]]
    if all(map(math.isnan, point)) or not parts:
        return '0' * len(observed), None
    values = [model.exact(operation, region_first, point, parts)
              for _, operation in PREDICATES for region_first in (False, True)]
    return ''.join(str(int(result)) for result, _ in values), values[-2][1]


def render():
    capture = json.loads((DIRECTORY / 'observations.json').read_text())
    rows = capture['rows']
    assert rows and len({row['id'] for row in rows}) == len(rows)
    divergences = {}
    lines = []
    for row in rows:
        observed = ''.join('-' if row[column] is None else str(int(row[column]))
                           for column in COLUMNS)
        expected, location = grade(row, observed)
        answers = {column: {'postgis': row[column], 'exact': wanted == '1'}
                   for column, raw, wanted in zip(COLUMNS, observed, expected, strict=True)
                   if raw != wanted}
        if answers:
            assert row['valid'] is True and location is not None
            assert all(type(answer['postgis']) is bool for answer in answers.values())
            divergences[row['id']] = {'classification': location, 'answers': answers}
        lines.append('\t'.join([row['id'], row['point_ewkb'] or '-', row['region_ewkb'] or '-',
                                observed, expected]))
    touches_divergences = {name for name, item in divergences.items()
                           if {'touches', 'touches_reverse'} & item['answers'].keys()}
    assert touches_divergences == {'overflow_square', 'overflow_triangle'}
    fields = {'generator': 'tools/point_region_touches_fixture.py',
              'cases': [row['id'] for row in rows], 'reference_divergences': divergences}
    return capture, fields, {'cases.tsv': ('\n'.join(lines) + '\n').encode()}


def manifest_sets():
    rows = json.loads((DIRECTORY / 'observations.json').read_text())['rows']
    return {DIRECTORY: {'cases': [row['id'] for row in rows]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'check'))
    args = parser.parse_args()
    capture, fields, rendered = render()
    files = {name: (DIRECTORY / name).read_bytes() for name in ('observations.json', 'capture.sql')}
    files.update(rendered)
    manifest_path = DIRECTORY / 'manifest.json'
    if args.command == 'generate':
        for name, data in rendered.items():
            (DIRECTORY / name).write_bytes(data)
        identity = {key: capture['observed'][key] for key in oracle.OBSERVED}
        identity.update(pin_image=oracle.PIN['image'], build=capture['build'], initdb=oracle.INITDB_ARGS)
        oracle.check_identity(identity)
        manifest = {**fields, 'reference': identity,
                    'sha256': oracle.digests(files)}
        manifest_path.write_bytes(oracle.encode(manifest))
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as error:
        raise oracle.StoredOracleError(f'Touches manifest is unreadable: {error}') from error
    manifest_cases.check(manifest_path, manifest_sets()[DIRECTORY])
    oracle.check(DIRECTORY, manifest, names=set(files), rendered=rendered, fields=fields)
    print(f'Point/region Touches fixture: {len(fields["cases"])} exact cases')


if __name__ == '__main__':
    main()
