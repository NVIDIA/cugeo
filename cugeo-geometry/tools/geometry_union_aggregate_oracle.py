#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the independent ST_Union aggregate corpus.

Owns the JSON/WKB records in backends/cuda/tests/geometry/fixtures/
union-aggregate. Every expected result comes from aggregate SQL on the pinned
reference, captured outside the repository; the independent finite input model corroborates complete
records except those of a case marked `modelled=False`, whose inputs lie off its grid.
`check` verifies the reference identity and the hashes of the stored records and of
the capture SQL (tools/oracle_manifest.py) and each record's stored inputs and SQL
against the generator; it needs no service, CUDA or product parser. Raw coordinate bits,
member boundaries and captured order are evidence, not public ordering or
numerical guarantees. Future SDK/SQL tests can read these JSON and WKB assets.

Run `uv run python tools/geometry_union_aggregate_oracle.py check`.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backends/cudf/tests/fixtures/stage_oracle'))
import generate as stage
import geometry_union_aggregate_model as model
import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'backends/cuda/tests/geometry/fixtures/union-aggregate'
require = model.require
SCHEMA = [['key', 'integer'], ['count_star', 'bigint'], ['count_geometry', 'bigint'],
          ['members', 'bigint[]'], ['geometry', 'geometry']]
INPUT_SCHEMA = [['id', 'bigint'], ['key', 'integer'], ['geometry', 'geometry']]


def render(value):
    return json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + '\n'


def manifest_sets():
    return {FIXTURE: {'cases': [case['name'] for case in model.cases()]}}


def specification(case):
    return json.loads(render(dict(case, inputs=[dict(row, wkb=None if row['geometry'] is None else
                                  model.encoded(row['geometry']).hex()) for row in case['inputs']])))


def statements(case):
    values = []
    for row in specification(case)['inputs']:
        geometry = ('NULL::geometry' if row['wkb'] is None else
                    f"ST_SetSRID(ST_GeomFromWKB(decode('{row['wkb']}','hex')),{case['srid']})")
        values.append(f"({row['id']}::bigint,{stage.sql_literal(row['key'])}::integer,{geometry})")
    source = ('VALUES ' + ','.join(values) if values else
              'SELECT NULL::bigint,NULL::integer,NULL::geometry WHERE false')
    if case['invalid']:
        source = f"SELECT 0::bigint,NULL::integer,{case['invalid']}"
    prefix = f'WITH src(id,key,geometry) AS ({source})'
    aggregate = ("SELECT " + ('key' if case['keyed'] else 'NULL::integer AS key') +
                 ',COUNT(*) AS count_star,COUNT(geometry) AS count_geometry,'
                 'array_agg(id ORDER BY id) AS members,ST_Union(geometry) AS geometry FROM src' +
                 (' GROUP BY key' if case['keyed'] else ''))
    sql = prefix + ' ' + aggregate + ' ORDER BY key NULLS FIRST'
    observation = '''json_build_object('key',key,'count_star',count_star,
      'count_geometry',count_geometry,'members',members,
      'geometry',json_build_object('ewkb',encode(ST_AsEWKB(geometry,'NDR'),'hex'),
        'type',ST_GeometryType(geometry),'dimensions',ST_NDims(geometry),
        'axes',ST_Zmflag(geometry),'srid',ST_SRID(geometry),'empty',ST_IsEmpty(geometry)))'''
    capture = (prefix + ', a AS (' + aggregate + ") SELECT json_build_object('inputs',"
               "(SELECT coalesce(json_agg(json_build_object('id',id,'key',key,'ewkb',"
               "encode(ST_AsEWKB(geometry,'NDR'),'hex')) ORDER BY id),'[]'::json) FROM src),"
               "'rows',(SELECT coalesce(json_agg(" + observation +
               " ORDER BY key NULLS FIRST),'[]'::json) FROM a))")
    return dict(sql=sql, input_sql=prefix + ' SELECT id,key,geometry FROM src ORDER BY id',
                capture_sql=capture)


def parsed(statement, reply, width, **kwargs):
    return stage.reply_rows(statement, reply, width, **kwargs)




def _describe_sql(sql):
    return sql + '\n\\gdesc\n'


def capture_sql():
    """The SQL that captured each case, in order: an invalid case's aggregate, which must
    raise, or a valid case's capture and the column descriptions of its aggregate and inputs."""
    texts = []
    for case in model.cases():
        queries = statements(case)
        texts += ([queries['sql']] if case['invalid'] else
                  [queries['capture_sql'], _describe_sql(queries['sql']), _describe_sql(queries['input_sql'])])
    return '\n'.join(texts) + '\n'


def payload_from_reply(statement, reply):
    cells = parsed(statement, reply, 1)
    require(len(cells) == 1 and cells[0][0] is not None, 'capture result cardinality')
    payload = json.loads(cells[0][0])
    require(isinstance(payload, dict) and set(payload) == {'inputs', 'rows'} and
            isinstance(payload['inputs'], list) and isinstance(payload['rows'], list), 'capture payload shape')
    return payload




def tree_facts(geometry):
    require(set(geometry) == {'ewkb', 'type', 'dimensions', 'axes', 'srid', 'empty'}, 'geometry fields')
    tree = model.decode(geometry['ewkb'])
    if tree is None:
        require(all(value is None for value in geometry.values()), 'NULL geometry metadata')
        return None
    family, axes, srid, value = tree
    empty = tree_empty(tree)
    wanted = dict(ewkb=geometry['ewkb'], type='ST_' + model.NAMES[family - 1],
                  dimensions=2 + (axes != 0) + (axes == 3), axes={0: 0, 1: 2, 2: 1, 3: 3}[axes],
                  srid=srid, empty=empty)
    require(render(geometry) == render(wanted), 'geometry metadata differs from EWKB')
    return tree


def tree_empty(tree):
    family, _, _, value = tree
    if family == 1:
        return all(math.isnan(struct.unpack('>d', bytes.fromhex(v))[0])
                   for v in value)
    return not value if family < 4 else all(map(tree_empty, value))


def validate(record, case):
    require(set(record) == {'spec', 'queries', 'outcome', 'error', 'schema', 'input_schema',
                            'inputs', 'rows', 'raw_reply'}, 'record fields')
    require(render(record['spec']) == render(specification(case)), 'source input inventory')
    require(record['queries'] == statements(case), 'query provenance')
    if case['invalid']:
        require(record['outcome'] == 'error', 'reference-invalid outcome')
        require(set(record['error']) == {'sqlstate', 'message'}, 'error fields')
        require(record['error']['sqlstate'] == 'XX000' and
                isinstance(record['error']['message'], str) and bool(record['error']['message'].strip()),
                'reference SQLSTATE/diagnostic')
        require(record['schema'] is None and record['input_schema'] is None and
                record['rows'] == [] and record['inputs'] == [] and record['raw_reply'] is None,
                'error has result data')
        return
    require(record['outcome'] == 'rows' and record['error'] is None, 'unknown/missing outcome')
    require(record['schema'] == SCHEMA and record['input_schema'] == INPUT_SCHEMA, 'result schema')
    payload = payload_from_reply(record['queries']['capture_sql'], record['raw_reply'])
    require(render(payload) == render({'inputs': record['inputs'], 'rows': record['rows']}),
            'native reply differs')
    require(len(record['inputs']) == len(case['inputs']), 'input row cardinality')
    for actual, source in zip(record['inputs'], case['inputs'], strict=True):
        require(set(actual) == {'id', 'key', 'ewkb'} and
                type(actual['key']) in (int, type(None)), 'input row types')
        require(type(actual['id']) is int and actual['id'] == source['id'] and
                actual['key'] == source['key'], 'input row association')
        tree = model.decode(actual['ewkb'])
        if source['geometry'] is None:
            require(tree is None, 'input NULL')
        else:
            require(tree is not None and tree[:3] == [source['geometry'][0], 0, case['srid']],
                    'input geometry type/axes/SRID')
            wanted = model.decode(model.encoded(source['geometry']).hex())
            def identity(node):
                node[2] = case['srid']
                if node[0] >= 4:
                    for child in node[3]:
                        identity(child)
            identity(wanted)
            require(tree == wanted, 'input coordinate/member evidence')
    groups = {}
    for source in case['inputs']:
        groups.setdefault(source['key'] if case['keyed'] else None, []).append(source)
    if not case['keyed']:
        groups.setdefault(None, [])
    keys = sorted(groups, key=lambda key: (key is not None, key or 0))
    require([row['key'] for row in record['rows']] == keys, 'model group domain')
    for row in record['rows']:
        require(type(row['key']) in (int, type(None)), 'result key type')
        sources = groups[row['key']]
        require(set(row) == {'key', 'count_star', 'count_geometry', 'members', 'geometry'} and
                type(row['count_star']) is int and type(row['count_geometry']) is int, 'result row types')
        members = [r['id'] for r in sources] if sources else None
        require(row['members'] == members and (members is None or
                all(type(member) is int for member in row['members'])), 'model group member association')
        require(row['count_star'] == len(sources) and
                row['count_geometry'] == sum(r['geometry'] is not None for r in sources),
                'model counts/multiplicity')
        tree = tree_facts(row['geometry'])
        if case.get('modelled', True):
            model.check_geometry([r['geometry'] for r in sources], tree, case['srid'])


def check_records(records):
    cases = model.cases()
    require(bool(cases), 'empty source corpus')
    require(len(records) == len(cases), 'record case cardinality')
    for record, case in zip(records, cases, strict=True):
        validate(record, case)




def _fields():
    return dict(generator='tools/geometry_union_aggregate_oracle.py', cases=manifest_sets()[FIXTURE]['cases'])


def check_offline(directory=FIXTURE):
    """Return every complete captured record after the stored-oracle and independent semantic checks."""
    manifest_cases.check(directory / 'manifest.json', manifest_sets()[FIXTURE])
    require(sorted(p.name for p in directory.iterdir()) == ['cases.json', 'manifest.json'], 'fixture file set')
    manifest = json.loads((directory / 'manifest.json').read_text())
    oracle_manifest.check(directory, manifest, fields=_fields(), capture=capture_sql())
    records = json.loads((directory / 'cases.json').read_bytes())
    check_records(records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check'])
    parser.add_argument('--directory', type=Path, default=FIXTURE)
    args = parser.parse_args()
    check_offline(args.directory)
    print(f'PASS aggregate corpus {args.mode}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
