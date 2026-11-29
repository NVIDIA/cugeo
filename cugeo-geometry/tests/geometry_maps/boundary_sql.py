# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL Boundary qualification against the sealed SDK PostGIS capture.

Run this file with an installed cugeo.geometry and CUGEO_GEOMETRY_CUDF_LIBRARY under
tools/gpu_run. No reference service or host geometry engine runs.
"""

import gc
import hashlib
import json
from pathlib import Path
import struct
import unittest

import cugeo.geometry as geo
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'backends/cuda/tests/geometry/fixtures/boundary'


def captured():
    manifest = json.loads((FIXTURE / 'manifest.json').read_text())
    data = (FIXTURE / 'answers.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest['sha256']['answers.jsonl']
    rows = json.loads(data)
    assert rows and [row['name'] for row in rows] == manifest['cases']
    return rows


def source(session, cells, *, typed=True):
    metadata = {
        b'ARROW:extension:name': b'geoarrow.wkb',
        b'ARROW:extension:metadata': b'{"crs":"3857","crs_type":"srid"}',
    } if typed else None
    field = pa.field('g', pa.binary(), metadata=metadata)
    table = pa.Table.from_arrays([
        pa.array(range(len(cells)), pa.int64()),
        pa.array(cells, pa.binary()),
    ], schema=pa.schema([pa.field('id', pa.int64()), field]))
    return session.table_from_arrow(table)


def compare(table, expected):
    assert table.column_names == ['id', 'boundary'], table.schema
    assert table.schema.field('boundary').metadata[b'spatial-cudf.geometry-encoding'] == b'ewkb'
    assert table['id'].to_pylist() == [row[0] for row in expected]
    assert table['boundary'].to_pylist() == [row[1] for row in expected]


def assert_refusal(session, sql, tables, status):
    with unittest.TestCase().assertRaises(geo.QueryError) as refused:
        session.sql(sql, tables=tables, geometry_encoding='ewkb')
    error = refused.exception
    assert (error.refusal_class, error.sqlstate) == ('missing_capability', '0A000'), vars(error)
    assert error.native_status == geo.NATIVE_STATUS[status], vars(error)


def qualify():
    rows = captured()
    inputs = [None if row['input_ewkb'] is None else bytes.fromhex(row['input_ewkb']) for row in rows]
    expected = [(i, None if row['output_ewkb'] is None else bytes.fromhex(row['output_ewkb']))
                for i, row in enumerate(rows)]
    query = 'SELECT id, ST_Boundary(g) AS boundary FROM v'
    session = geo.Session()
    table = source(session, inputs)
    results = [(session.sql(query + ' ORDER BY id', tables={'v': table}, geometry_encoding='ewkb'), expected),
               (session.sql(query + ' WHERE id > 2 ORDER BY id DESC LIMIT 5', tables={'v': table},
                            geometry_encoding='ewkb'), list(reversed(expected[3:]))[:5]),
               (session.sql(query + ' LIMIT 0', tables={'v': table}, geometry_encoding='ewkb'), [])]
    nulls = source(session, [None, None])
    results.append((session.sql(query + ' ORDER BY id', tables={'v': nulls}, geometry_encoding='ewkb'),
                    [(0, None), (1, None)]))
    zero = source(session, [])
    results.append((session.sql(query, tables={'v': zero}, geometry_encoding='ewkb'), []))
    repeats = [5, 0, 5, 2]
    repeated = source(session, [inputs[i] for i in repeats])
    results.append((session.sql(query + ' ORDER BY id', tables={'v': repeated}, geometry_encoding='ewkb'),
                    [(ordinal, expected[i][1]) for ordinal, i in enumerate(repeats)]))
    for result, _ in results:
        assert result.type_metadata[1]['data']['kind'] == 'Geometry', result.type_metadata
    del table, nulls, zero, repeated
    session.close()
    del session
    gc.collect()
    for result, want in results:
        compare(result.to_arrow(), want)
    host = results[0][0].to_arrow()
    # A typed EMPTY substitution and an occurrence permutation both change meaning.
    corrupt = list(expected)
    empty = next(i for i, row in enumerate(rows) if row['name'] == 'polygon_empty')
    corrupt[empty] = (empty, expected[0][1])
    for wrong in [corrupt, list(reversed(expected))]:
        with unittest.TestCase().assertRaises(AssertionError):
            compare(host, wrong)

    # These are valid geometries outside the Boundary input profile.
    linear = next(value for row, (_, value) in zip(rows, expected) if row['name'] == 'shell')
    collection = next(value for row, (_, value) in zip(rows, expected) if row['name'] == 'multi_empty')
    multiline = next(value for row, (_, value) in zip(rows, expected) if row['name'] == 'hole')
    multipoint = struct.pack('<BIiI', 1, 0x20000004, 3857, 1) + struct.pack('<BI2d', 1, 1, 2, 3)
    unsupported_cells = [inputs[0], linear, collection, multiline, multipoint]
    xyz = struct.pack('<BIi3d', 1, 0xA0000001, 3857, 2, 3, 4)
    with geo.Session() as session:
        # Returning the Binary column as well leaves the WKB decode in the program.
        for typed, returns_raw in [(True, False), (False, False), (False, True)]:
            tables = {'v': source(session, unsupported_cells, typed=typed)}
            operand = 'g' if typed else 'ST_GeomFromWKB(g, 3857)'
            boundary = f'ST_Boundary({operand})'
            fields = 'id, g AS raw' if returns_raw else 'id'
            project = f'SELECT {fields}, {boundary} AS boundary FROM v'
            single_row = [expected[0]]
            case_rows = single_row + [(i, None) for i in range(1, len(unsupported_cells))]
            for sql, want in [
                (project + ' WHERE id = 0', single_row),
                (project.replace('FROM v', 'FROM (SELECT * FROM v ORDER BY id LIMIT 1) kept'), single_row),
                (f'SELECT {fields}, CASE WHEN id = 0 THEN {boundary} ELSE NULL::geometry END AS boundary '
                 'FROM v ORDER BY id', case_rows),
            ]:
                result = session.sql(sql, tables=tables, geometry_encoding='ewkb').to_arrow()
                if returns_raw:
                    assert result['raw'].to_pylist() == [unsupported_cells[i] for i, _ in want]
                    result = result.select(['id', 'boundary'])
                compare(result, want)
            for index in range(1, len(unsupported_cells)):
                assert_refusal(session, project + f' WHERE id = {index}', tables, 'BACKEND_MISMATCH')
        for typed in (True, False):
            xyz_table = source(session, [xyz], typed=typed)
            operand = 'g' if typed else 'ST_GeomFromWKB(g, 3857)'
            assert_refusal(session, f'SELECT ST_NPoints(ST_Boundary({operand})) FROM v',
                           {'v': xyz_table}, 'NOT_EXECUTABLE')

        tables = {'v': source(session, [inputs[0], xyz], typed=False)}
        boundary = 'ST_Boundary(ST_GeomFromWKB(g, 3857))'
        guarded = session.sql(
            f'SELECT g AS raw, ST_AsEWKB(CASE WHEN id = 0 THEN {boundary} END) AS boundary '
            'FROM v ORDER BY id',
            tables=tables,
        ).to_arrow()
        assert guarded['raw'].to_pylist() == [inputs[0], xyz]
        assert guarded['boundary'].to_pylist() == [expected[0][1], None]
        assert_refusal(session, f'SELECT g AS raw, ST_AsEWKB({boundary}) FROM v WHERE id = 1',
                       tables, 'NOT_EXECUTABLE')
    return {'capture_rows': len(rows), 'retained_results': len(results),
            'wrong_oracles_rejected': 2, 'demanded_capability_refusals': 3 * (len(unsupported_cells) - 1) + 3}


if __name__ == '__main__':
    print(json.dumps(qualify(), sort_keys=True))
