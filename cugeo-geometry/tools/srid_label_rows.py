# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SRID row inputs and exact result comparison for srid_label_fixture.

Inputs use ordinary Arrow columns and the shared ISO WKB encoders. Results
compare full rows as bags, or bags within ordered equal-key groups. Geometry
compares exact EWKB bytes; schemas compare names, PostgreSQL type names and
typmods, without database-local OIDs. This module establishes no GPU capability.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import json

import pyarrow as pa
import wkb_emptiness_file_fixture as wkb

INT_MIN, INT_MAX = -2147483648, 2147483647
BASE = {"Point": 1, "LineString": 2, "Polygon": 3, "MultiPoint": 4,
        "MultiLineString": 5, "MultiPolygon": 6, "GeometryCollection": 7}
DIMS = {"XY": "xy", "XYZ": "z", "XYM": "m", "XYZM": "zm"}


def pt(dims, *values):
    return ("Point", dims, tuple(values) if values else None)


def ls(dims, points):
    return ("LineString", dims, points)


def pg(dims, rings):
    return ("Polygon", dims, rings)


def multi(kind, dims, parts):
    return (kind, dims, parts)


def iso_wkb(geometry, order="NDR"):
    kind, dims, body = geometry
    dim, little = DIMS[dims], order == "NDR"
    if kind == "Point":
        values = body if body is not None else [wkb.NAN] * wkb.AXES[dim]
        return wkb.point(values, dim, little, rest=[])
    if kind == "LineString":
        return wkb.line(body, dim, little)
    if kind == "Polygon":
        return wkb.polygon(body, dim, little)
    return wkb.multi(BASE[kind], [iso_wkb(child, order) for child in body], dim, little)


SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]
GEOMS = {
    "P1": pt("XY", 1, 2),
    "P2": pt("XY", -73.985, 40.758),
    "P3": pt("XY", 0.1, 0.2),
    "LS1": ls("XY", [(0, 0), (1, 1), (2, 0)]),
    "LS2": ls("XY", [(-1.5, 2.25), (3.75, -4.125)]),
    "PG1": pg("XY", [SQUARE]),
    "PG2": pg("XY", [[(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)], [(2, 2), (2, 3), (3, 3), (3, 2), (2, 2)]]),
    "MP1": multi("MultiPoint", "XY", [pt("XY", 1, 1), pt("XY", 2, 2)]),
    "ML1": multi("MultiLineString", "XY", [ls("XY", [(0, 0), (1, 1)]), ls("XY", [(2, 2), (3, 3), (4, 2)])]),
    "MPG1": multi("MultiPolygon", "XY", [pg("XY", [[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]]),
                                          pg("XY", [[(2, 2), (3, 2), (3, 3), (2, 3), (2, 2)]])]),
    "GC1": multi("GeometryCollection", "XY", [pt("XY", 1, 1), ls("XY", [(0, 0), (1, 1)])]),
    "E_PT": pt("XY"),
    "E_LS": ls("XY", []),
    "E_PG": pg("XY", []),
    "E_MP": multi("MultiPoint", "XY", []),
    "E_ML": multi("MultiLineString", "XY", []),
    "E_MPG": multi("MultiPolygon", "XY", []),
    "E_GC": multi("GeometryCollection", "XY", []),
    "PZ": pt("XYZ", 1, 2, 3),
    "PM": pt("XYM", 1, 2, 4),
    "PZM": pt("XYZM", 1, 2, 3, 4),
    "LSZ": ls("XYZ", [(0, 0, 1), (1, 1, 2)]),
    "PGM": pg("XYM", [[(0, 0, 1), (4, 0, 2), (4, 4, 3), (0, 4, 4), (0, 0, 1)]]),
    "MPZM": multi("MultiPoint", "XYZM", [pt("XYZM", 1, 1, 1, 1), pt("XYZM", 2, 2, 2, 2)]),
    "E_PTZ": pt("XYZ"),
    "E_LSM": ls("XYM", []),
    "GCZ": multi("GeometryCollection", "XYZ", [pt("XYZ", 1, 1, 1), ls("XYZ", [(0, 0, 0), (1, 1, 1)])]),
    "MPGZ": multi("MultiPolygon", "XYZ", [pg("XYZ", [[(0, 0, 5), (1, 0, 5), (1, 1, 5), (0, 1, 5), (0, 0, 5)]])]),
    "MLM": multi("MultiLineString", "XYM", [ls("XYM", [(0, 0, 7), (1, 1, 8)])]),
}

T_ROWS = [
    (1, "a", "P1", "NDR", 0), (2, "b", "P1", "NDR", 4326), (3, "c", "P1", "NDR", 3857),
    (4, "d", "P2", "NDR", 123456), (5, "e", "LS1", "NDR", 999000), (6, "f", "LS2", "NDR", 999999),
    (7, "g", "PG1", "NDR", -1), (7, "g2", "PG1", "NDR", 4326), (8, "h", "PG2", "NDR", INT_MIN),
    (9, "i", "MP1", "NDR", INT_MAX), (10, "j", "ML1", "NDR", 1000000), (11, "k", "MPG1", "NDR", 1000998),
    (12, "l", "GC1", "NDR", None), (13, "m", "P3", "NDR", 4326), (13, "m", "P3", "NDR", 4326),
    (14, None, "LS1", "NDR", 3857), (15, "dup", None, None, 4326), (16, "dup", None, None, -1),
    (17, "n", None, None, None), (18, "o", "E_PT", "NDR", 4326), (19, "p", "E_LS", "NDR", 0),
    (20, "q", "E_PG", "NDR", 1000998), (21, "r", "E_MP", "NDR", None), (22, "s", "E_ML", "NDR", INT_MIN),
    (23, "t", "E_MPG", "NDR", INT_MAX), (24, "u", "E_GC", "NDR", 3857), (25, "v", "P1", "XDR", 999000),
    (26, "w", "PG1", "XDR", 1000000), (27, "x", "MPG1", "NDR", 123456), (28, "y", "GC1", "NDR", 4326),
    (29, "z", "MP1", "NDR", 0), (30, "aa", "ML1", "NDR", 999999), (31, "bb", "PG2", "NDR", -1),
    (32, "cc", "P2", "NDR", None), (33, "dd", "E_PT", "NDR", -1), (34, "ee", "LS2", "NDR", INT_MAX),
]
T_ZM_ROWS = [
    (101, "pz", "PZ", "NDR", 4326), (101, "pz2", "PZ", "NDR", 1000998), (102, "pm", "PM", "NDR", 3857),
    (103, "pzm", "PZM", "NDR", 1000000), (104, "lsz", "LSZ", "NDR", -1), (105, "pgm", "PGM", "NDR", 999999),
    (106, "mpzm", "MPZM", "NDR", None), (107, "eptz", "E_PTZ", "NDR", 4326), (108, "elsm", "E_LSM", "NDR", 0),
    (109, "gcz", "GCZ", "NDR", 123456), (110, "nullg", None, None, 4326), (112, "mpgz", "MPGZ", "XDR", INT_MIN),
    (113, "mlm", "MLM", "NDR", INT_MAX),
]
K_ROWS = [(1, "k1"), (7, "k7"), (13, "k13"), (15, "k15"), (17, "k17"), (24, "k24"),
          (40, "absent40"), (40, "absent40b"), (41, "absent41")]
BAD_ROWS = [(900, "truncated", "01", 4326)]

SETSRID = "ST_SetSRID(ST_GeomFromWKB(g), s)"
# One label literal for every row of t: (case name, SQL literal).
LITERAL_LABELS = (("literal_4326", "4326"), ("literal_zero", "0"), ("literal_negative", "-1"),
                  ("literal_clamped", "1000000"), ("literal_null", "NULL"))


@dataclass(frozen=True)
class LimitedQuery:
    """Scalar id filter, order and LIMIT shared by SQL rendering and captured-key checks."""
    limit: int
    descending: bool = False
    minimum_id: int | None = None
    minimum_inclusive: bool = True

    def entry(self, name):
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError('LIMIT must be a nonnegative integer')
        predicate = '' if self.minimum_id is None else (
            f" WHERE id {'>=' if self.minimum_inclusive else '>'} {self.minimum_id}")
        direction = ' DESC' if self.descending else ''
        sql = f'SELECT id, {SETSRID} AS geom FROM t{predicate} ORDER BY id{direction} LIMIT {self.limit}'
        return name, sql, {'kind': 'ordered_groups', 'key': 0, 'limit': self.limit}

    def keys(self):
        keys = [row[0] for row in T_ROWS if self.minimum_id is None or row[0] is not None and
                (row[0] >= self.minimum_id if self.minimum_inclusive else row[0] > self.minimum_id)]
        return sorted(keys, key=lambda key: (key is None, key), reverse=self.descending)


LIMITED_QUERIES = {
    'sort_desc_limit10': LimitedQuery(10, descending=True),
    'sort_desc_limit23': LimitedQuery(23, descending=True),
    'sort_asc_limit8': LimitedQuery(8),
    'filter_sort_limit': LimitedQuery(9, minimum_id=5),
}


def queries():
    return [
        ("base", "SELECT id, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t", {"kind": "multiset"}),
        ("base_payload", "SELECT id, payload, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t", {"kind": "multiset"}),
        ("subquery", "SELECT u.id, u.geom FROM (SELECT id, payload, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom "
                     "FROM t) AS u", {"kind": "multiset"}),
        ("subquery_renamed", "SELECT v.k, v.gg FROM (SELECT id AS k, ST_SetSRID(ST_GeomFromWKB(g), s) AS gg "
                             "FROM t) AS v", {"kind": "multiset"}),
        ("filter_range", "SELECT id, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t WHERE id BETWEEN 5 AND 16",
         {"kind": "multiset"}),
        ("filter_in", "SELECT id, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t WHERE id IN (2, 7, 13, 15, 25)",
         {"kind": "multiset"}),
        ("sort_desc", "SELECT id, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t ORDER BY id DESC",
         {"kind": "ordered_groups", "key": 0}),
        LIMITED_QUERIES["sort_desc_limit10"].entry("sort_desc_limit10"),
        LIMITED_QUERIES["sort_desc_limit23"].entry("sort_desc_limit23"),
        LIMITED_QUERIES["sort_asc_limit8"].entry("sort_asc_limit8"),
        LIMITED_QUERIES["filter_sort_limit"].entry("filter_sort_limit"),
        ("left_join_above", "SELECT k.kid AS id, ST_SetSRID(ST_GeomFromWKB(t.g), t.s) AS geom FROM k "
                            "LEFT JOIN t ON t.id = k.kid", {"kind": "multiset"}),
        ("left_join_subquery", "SELECT k.kid AS id, x.geom FROM k LEFT JOIN (SELECT id, "
                               "ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t) AS x ON x.id = k.kid",
         {"kind": "multiset"}),
        ("self_join_next_id", "SELECT a.id, ST_SetSRID(ST_GeomFromWKB(a.g), a.s) AS geom_a, "
                              "ST_SetSRID(ST_GeomFromWKB(b.g), b.s) AS geom_b FROM t AS a JOIN t AS b "
                              "ON b.id = a.id + 1", {"kind": "multiset"}),
        ("self_join_same_id_distinct_labels", "SELECT a.id, ST_SetSRID(ST_GeomFromWKB(a.g), a.s) AS geom_a, "
                                              "ST_SetSRID(ST_GeomFromWKB(b.g), b.s) AS geom_b FROM t AS a "
                                              "JOIN t AS b ON b.id = a.id AND b.s IS DISTINCT FROM a.s",
         {"kind": "multiset"}),
        ("zm_base", "SELECT id, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t_zm", {"kind": "multiset"}),
        ("label_normalization", "SELECT l.s, ST_SRID(ST_SetSRID('POINT EMPTY'::geometry, l.s)) AS stored "
                                "FROM (SELECT s FROM t UNION SELECT s FROM t_zm) AS l", {"kind": "multiset"}),
        ("row_facts", "SELECT id, payload, s, encode(g, 'hex') AS g_hex, "
                      f"encode(ST_AsEWKB({SETSRID}), 'hex') AS ewkb, ST_SRID({SETSRID}) AS srid, "
                      f"GeometryType({SETSRID}) AS family, ST_IsEmpty({SETSRID}) AS is_empty, "
                      f"ST_NDims({SETSRID}) AS ndims, ST_Zmflag({SETSRID}) AS zmflag, "
                      f"ST_AsEWKT({SETSRID}) AS ewkt FROM t", {"kind": "multiset"}),
        ("zm_row_facts", "SELECT id, payload, s, encode(g, 'hex') AS g_hex, "
                         f"encode(ST_AsEWKB({SETSRID}), 'hex') AS ewkb, ST_SRID({SETSRID}) AS srid, "
                         f"GeometryType({SETSRID}) AS family, ST_IsEmpty({SETSRID}) AS is_empty, "
                         f"ST_NDims({SETSRID}) AS ndims, ST_Zmflag({SETSRID}) AS zmflag, "
                         f"ST_AsEWKT({SETSRID}) AS ewkt FROM t_zm", {"kind": "multiset"}),
        *((name, f"SELECT id, ST_SetSRID(ST_GeomFromWKB(g), {label}) AS geom FROM t", {"kind": "multiset"})
          for name, label in LITERAL_LABELS),
        ("invalid_wkb_statement", "SELECT id, ST_SetSRID(ST_GeomFromWKB(g), s) AS geom FROM t_bad",
         {"kind": "multiset"}),
    ]


def tables():
    """Ordinary source tables; no GeoParquet metadata or implicit CRS."""
    schema = pa.schema([('id', pa.int64()), ('payload', pa.string()),
                        ('g', pa.binary()), ('s', pa.int32())])
    result = {}
    for name, records in (('t', T_ROWS), ('t_zm', T_ZM_ROWS)):
        result[name] = pa.Table.from_pylist([
            dict(id=i, payload=p, g=None if key is None else iso_wkb(GEOMS[key], order), s=s)
            for i, p, key, order, s in records], schema=schema)
    result['k'] = pa.Table.from_pylist([dict(kid=i, tag=t) for i, t in K_ROWS],
                                     schema=pa.schema([('kid', pa.int64()), ('tag', pa.string())]))
    result['t_bad'] = pa.Table.from_pylist([
        dict(id=i, payload=p, g=bytes.fromhex(g), s=s) for i, p, g, s in BAD_ROWS], schema=schema)
    return result


def inputs():
    return {name: {'schema': [(f.name, str(f.type), f.nullable) for f in table.schema],
                   'rows': [[v.hex() if isinstance(v, bytes) else v for v in row.values()]
                            for row in table.to_pylist()]}
            for name, table in tables().items()}


def corpus():
    result = {'cases': [], 'invalid': []}
    for name, sql, ordering in queries():
        group = 'invalid' if name == 'invalid_wkb_statement' else 'cases'
        result[group].append(dict(name=name, sql=sql, ordering=ordering, tier='merge',
                                  scope='zm_reference' if name.startswith('zm_') else 'xy_reference'))
    return result


def normalized(answer):
    """Validate typed result cells; return hashable complete rows with exact EWKB."""
    columns, rows, error = (answer[k] for k in ('columns', 'rows', 'error'))
    if (not isinstance(columns, list) or not columns or not isinstance(rows, list)
            or any(not isinstance(c, dict) or set(c) != {'name', 'type', 'typmod'}
                   or not isinstance(c['name'], str) or type(c['typmod']) is not int
                   or c['type'] not in ('geometry', 'int8', 'int4', 'int2', 'text', 'bool') for c in columns)):
        raise ValueError('missing or malformed result schema/rows')
    if error is not None:
        if (not isinstance(error, dict) or set(error) != {'sqlstate', 'message'}
                or not isinstance(error['sqlstate'], str) or len(error['sqlstate']) != 5
                or error['sqlstate'] == '00000' or not isinstance(error['message'], str)
                or not error['message'] or rows):
            raise ValueError('malformed statement error or partial result')
        return []
    if not rows:
        raise ValueError('empty successful SRID result')
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != len(columns):
            raise ValueError('result row width differs')
        values = []
        for value, column in zip(row, columns):
            kind = column['type']
            if value is None:
                values.append(None)
                continue
            if kind == 'geometry':
                raw = value if isinstance(value, bytes) else bytes.fromhex(value)
                if not raw:
                    raise ValueError('empty geometry bytes')
                value = raw.hex()
            elif kind.startswith('int'):
                if type(value) not in (str, int):
                    raise ValueError('noninteger result cell')
                value = int(value)
                bits = {'int8': 64, 'int4': 32, 'int2': 16}[kind]
                if not -(2**(bits - 1)) <= value < 2**(bits - 1):
                    raise ValueError('out of range result cell')
            elif kind == 'bool':
                if not (type(value) is bool or type(value) is str and value in ('t', 'f')):
                    raise ValueError('nonboolean result cell')
                value = value is True or value == 't'
            elif not isinstance(value, str):
                raise ValueError('nontext result cell')
            values.append(value)
        result.append(tuple(values))
    return result


def compare(expected, candidate):
    """Compare schema, SQLSTATE and complete rows using the expected ordering contract.

    Candidates use columns(name,type,typmod), rows and error(sqlstate,message)
    with geometry bytes or hex and integer cells as integers or decimal text.
    Malformed candidates fail. Notice counts and diagnostic text are not equality.
    """
    try:
        want, got = normalized(expected['answer']), normalized(candidate)
        if (expected['answer']['columns'] != candidate['columns']
                or (expected['answer']['error'] or {}).get('sqlstate') != (candidate['error'] or {}).get('sqlstate')):
            return False
        order = expected['ordering']
        if order['kind'] == 'multiset':
            return Counter(want) == Counter(got)
        if order['kind'] != 'ordered_groups':
            return False
        key = order['key']
        if [r[key] for r in want] != [r[key] for r in got]:
            return False
        runs = lambda rows: [Counter(g) for _, g in groupby(rows, key=lambda r: r[key])]
        return runs(want) == runs(got)
    except (KeyError, ValueError, TypeError, IndexError):
        return False


def canonical_answer(answer, ordering):
    rows = normalized(answer)
    key = lambda row: json.dumps(row, ensure_ascii=False)
    if ordering['kind'] == 'multiset':
        rows.sort(key=key)
    elif ordering['kind'] == 'ordered_groups':
        rows = [row for _, group in groupby(rows, key=lambda r: r[ordering['key']])
                for row in sorted(group, key=key)]
    else:
        raise ValueError('unknown ordering contract')
    return dict(columns=answer['columns'], rows=[list(r) for r in rows], error=answer['error'])


def limit_boundaries():
    """Require generated limited SQL/spec agreement and complete source-key tie groups."""
    limited = [entry for entry in queries() if entry[0] in LIMITED_QUERIES]
    if limited != [spec.entry(name) for name, spec in LIMITED_QUERIES.items()]:
        raise ValueError('limited SQL/ordering differs from its specification')
    result = {}
    for name, spec in LIMITED_QUERIES.items():
        keys, limit = spec.keys(), spec.limit
        if 0 < limit < len(keys) and keys[limit - 1] == keys[limit]:
            raise ValueError(f'{name}: LIMIT splits a tie group')
        selected = keys[:limit]
        result[name] = (selected[-1] if selected else None, keys[limit] if limit < len(keys) else None)
    return result


def validate_limited_answer(case):
    """Captured id keys equal the SQL specification's complete ordered prefix, including multiplicity."""
    spec = LIMITED_QUERIES.get(case['name'])
    if spec is not None:
        actual = [row[0] for row in normalized(case['answer'])]
        if actual != spec.keys()[:spec.limit]:
            raise ValueError(f"{case['name']}: captured LIMIT keys/cardinality differ")
