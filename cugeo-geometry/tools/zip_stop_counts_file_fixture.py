#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check ZIP stop-count SQL captures.

Owns tests/fixtures/rapids-workflows/zip-stop-counts inputs, answers and manifest.
Synthetic WKB uses EPSG:4326 longitude/latitude degrees. Answers retain typed
unordered row bags, bytea as PostgreSQL hex. check verifies retained
provenance/hashes offline without STAGE_ORACLE_DATABASE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases
import oracle_manifest
import wkb_emptiness_file_fixture as wkb

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/rapids-workflows/zip-stop-counts'
CASES = ('CA', 'NV', 'ZZ')
STAGES = ('selected', 'memberships', 'grouped', 'final')
CLOSE_COLUMNS = ()
SOURCE = {'url': 'https://github.com/rapidsai/cuspatial/blob/126ef134df17350dd7ac9d700dd35555f575b039/notebooks/ZipCodes_Stops_PiP_cuSpatial.ipynb',
          'sha256': '6638376220665abd54a61171f4b9a64c0308ea534a4ea1f41865e829e64e339a',
          'cells': {'inputs': [7, 8, 9, 10, 11, 12, 13, 14], 'selected': [15, 16],
                    'memberships': [20], 'grouped': [23], 'final': [24]}}
CRS = {'type': 'GeographicCRS', 'name': 'WGS 84', 'id': {'authority': 'EPSG', 'code': 4326},
       'datum': {'type': 'GeodeticReferenceFrame', 'name': 'World Geodetic System 1984',
                 'ellipsoid': {'name': 'WGS 84', 'semi_major_axis': 6378137,
                               'inverse_flattening': 298.257223563}},
       'coordinate_system': {'subtype': 'ellipsoidal', 'axis': [
           {'name': 'Geodetic latitude', 'abbreviation': 'Lat', 'direction': 'north', 'unit': 'degree'},
           {'name': 'Geodetic longitude', 'abbreviation': 'Lon', 'direction': 'east', 'unit': 'degree'}]}}
FIELDS = {'zips': [('zcta5ce10', pa.string()), ('intptlon10', pa.float64()),
                   ('intptlat10', pa.float64()), ('geometry', pa.binary())],
          'states': [('stusps', pa.string()), ('geometry', pa.binary())],
          'stops': [('stop_id', pa.int64()), ('geometry', pa.binary())]}
PG = {pa.string(): 'text', pa.float64(): 'double precision', pa.binary(): 'bytea', pa.int64(): 'bigint'}
SELECTED = [['zcta5ce10', 'text'], ['intptlon10', 'double precision'],
            ['intptlat10', 'double precision'], ['stusps', 'text'], ['geometry', 'bytea']]
SCHEMAS = {'selected': SELECTED, 'memberships': [['stop_id', 'bigint'], ['zcta5ce10', 'text']],
           'grouped': [['zcta5ce10', 'text'], ['stop_count', 'bigint']],
           'final': SELECTED + [['stop_count', 'bigint']]}


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=1) + '\n').encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def environment():
    return {'python': '.'.join(map(str, sys.version_info[:3])), 'pyarrow': pa.__version__}


def schema(name):
    kinds = ['Point'] if name == 'stops' else ['Polygon', 'MultiPolygon']
    geo = {'version': '1.1.0', 'primary_column': 'geometry', 'columns': {
        'geometry': {'encoding': 'WKB', 'geometry_types': kinds, 'crs': CRS, 'edges': 'planar'}}}
    return pa.schema([pa.field(n, t, nullable=n not in ('stop_id', 'zcta5ce10', 'stusps'))
                      for n, t in FIELDS[name]], metadata={b'geo': encoded(geo)})


def tiny_rows():
    def box(*bounds):
        return wkb.polygon([wkb.square(*bounds)])
    zips = [
        ('00105', -119.5, 32.5, box(-120.5, 32.2, -119, 33)),
        ('00101', -123.5, 32.5, wkb.polygon([wkb.square(-123.8, 32.2, -121.2, 34.8),
                                          list(reversed(wkb.square(-123, 33, -122, 34)))])),
        ('00103', -123.6, 35.2, wkb.multi(6, [box(-123.8, 35, -123.4, 35.4),
                                                         box(-118, 33, -117, 34)])),
        ('00102', -123.4, 32.6, box(-123.7, 32.3, -123.1, 32.9)),
        ('00104', -121.6, 35.2, box(-121.8, 35, -121.4, 35.4)),
        ('00106', -123.5, 32.5, None), ('00107', -123.5, 32.5, wkb.polygon([])),
        ('00108', None, None, box(-123.7, 32.3, -123.1, 32.9)),
        ('00109', -120, 34, box(-123.7, 32.3, -123.1, 32.9))]
    stops = [(91, (-123.5, 32.5)), (73, (-123.8, 32.5)), (12, (-123.5, 32.5)),
             (8, (-122.5, 33.5)), (60, (-123, 33.5)), (44, (-123.6, 35.2)),
             (33, (-117.5, 33.5)), (19, (-119.5, 32.5)), (84, (-115, 38)),
             (5, None), (2, wkb.EMPTY_POINT)]
    return {'zips': [dict(zip((n for n, _ in FIELDS['zips']), row)) for row in zips],
            'stops': [{'stop_id': i, 'geometry': None if xy is None else wkb.point(xy)} for i, xy in stops],
            'states': [{'stusps': s, 'geometry': g} for s, g in [
                ('NV', box(-120, 32, -116, 36)), ('CA', box(-124, 32, -120, 36)),
                ('ZZ', wkb.polygon([])), ('NULL', None)]]}


def manifest_sets():
    return {FIXTURE: {'cases': list(CASES), 'documentation': ['README.md']}}


def sql_asset(name, state, root=FIXTURE):
    sql = (root / name).read_text().strip().rstrip(';')
    if state not in CASES or sql.count(":'state'") != 1:
        raise ValueError('undeclared state or parameter differs')
    return sql.replace(":'state'", f"'{state}'")


def stage_queries(state):
    """Return authored SELECTs in dependency order without changing their bytes."""
    import staged_sql

    return staged_sql.stage_queries(sql_asset("staged.sql", state), STAGES)


def _answer_sql(setup, stage):
    return setup + ';\n' + f"""SELECT json_build_object(
      'schema', (SELECT json_agg(json_build_array(attname, format_type(atttypid, atttypmod)) ORDER BY attnum)
                 FROM pg_attribute WHERE attrelid = 'pg_temp.{stage}'::regclass AND attnum > 0),
      'rows', COALESCE((SELECT json_agg(row_to_json(r)) FROM {stage} r), '[]'::json));"""


def _load_sql():
    statements = []
    for name, rows in tiny_rows().items():
        statements.append(f"CREATE TABLE {name} (" + ','.join(f'{n} {PG[t]}' for n, t in FIELDS[name]) + ');')
        for row in rows:
            values = ['NULL' if v is None else f"decode('{v.hex()}','hex')" if isinstance(v, bytes)
                      else "'" + str(v).replace("'", "''") + "'" for v in row.values()]
            statements.append(f"INSERT INTO {name} VALUES ({','.join(values)});")
    return '\n'.join(statements)


def capture_sql(root=FIXTURE):
    """The recorded capture SQL, which the manifest's `capture_sha256` pins, in order: the load, then
    each state's staged answers. The validity, complete-statement and shortcut queries only verify and
    are not part of it."""
    return '\n'.join([_load_sql(), *(_answer_sql(sql_asset('staged.sql', state, root), stage)
                                      for state in CASES for stage in STAGES)]) + '\n'


def check_assets(root=FIXTURE):
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest_cases.check(root / 'manifest.json', manifest_sets()[FIXTURE])
    if (manifest['source'] != SOURCE or
            manifest['generator'] != 'tools/zip_stop_counts_file_fixture.py' or
            manifest['parameters'] != {'default_state': 'CA', 'states': list(CASES)} or
            manifest['parameter_sha256'] != digest(encoded(manifest['parameters']))):
        raise ValueError('catalogue identity differs')
    env = manifest['environment']
    if set(env) != {'python', 'pyarrow'} or any(not re.fullmatch(r'\d+\.\d+\.\d+', v) for v in env.values()):
        raise ValueError('generation provenance differs')
    expected = {'complete.sql', 'staged.sql', *(f'{n}.parquet' for n in FIELDS),
                *(f'{s}-{stage}.json' for s in CASES for stage in STAGES)}
    oracle_manifest.check(root, manifest, names=expected, unrecorded={'README.md'}, capture=lambda: capture_sql(root))
    for name, rows in tiny_rows().items():
        path = root / f'{name}.parquet'
        oracle_manifest.check_table(f'{name}.parquet', pq.read_table(path),
                                    pa.Table.from_pylist(rows, schema=schema(name)))
        if pq.ParquetFile(path).metadata.created_by != f"parquet-cpp-arrow version {env['pyarrow']}":
            raise ValueError('recorded PyArrow provenance differs')
    for case in manifest['cases']:
        state = case['name']
        if case['declared_empty'] != (state == 'ZZ') or set(case['rows']) != set(STAGES):
            raise ValueError('case contract differs')
        for stage in STAGES:
            value = json.loads((root / f'{state}-{stage}.json').read_text())
            if (set(value) != {'schema', 'rows'} or value['schema'] != SCHEMAS[stage] or
                    len(value['rows']) != case['rows'][stage] or
                    (not value['rows']) != case['declared_empty']):
                raise ValueError('answer schema/count or unexamined case differs')
        sql_asset('complete.sql', state, root)
        sql_asset('staged.sql', state, root)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('mode', choices=['check'])
    parser.parse_args()
    check_assets()
    print(f'ZIP check: {len(CASES)} cases, retained identity and assets agree')


if __name__ == '__main__':
    main()
