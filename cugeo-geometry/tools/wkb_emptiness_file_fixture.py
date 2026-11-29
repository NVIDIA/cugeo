#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs, WKB encoders and offline checks of the ST_IsEmpty file fixture.

Owns crates/execution/tests/fixtures/wkb-emptiness inputs, SQL and
independent pinned SQL answers, including transport records/occurrence domains.
check validates capture integrity and input values, not recursive geometry
semantics (which need a reader). Boolean text is true/false; ordered cases
compare positionally, other answers as multisets.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/execution/tests/fixtures/wkb-emptiness"

import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402

SCHEMA = "wkb_emptiness"
GEO_VERSION = "1.1.0"
NAN = float("nan")

# ISO WKB dimension codes: XY, XYZ, XYM, XYZM.
DIMS = {"xy": 0, "z": 1000, "m": 2000, "zm": 3000}
AXES = {"xy": 2, "z": 3, "m": 3, "zm": 4}


def head(family: int, dim: str, little: bool) -> bytes:
    order = "<" if little else ">"
    return struct.pack(order + "BI", 1 if little else 0, family + DIMS[dim])


def coords(points, dim: str, little: bool) -> bytes:
    order = "<" if little else ">"
    out = b""
    for point in points:
        values = list(point) + [7.0] * (AXES[dim] - len(point))
        out += struct.pack(order + "d" * AXES[dim], *values[: AXES[dim]])
    return out


def point(xy, dim="xy", little=True, rest=None) -> bytes:
    values = list(xy) + (rest if rest is not None else [5.0] * (AXES[dim] - 2))
    return head(1, dim, little) + coords([values], dim, little)


def line(points, dim="xy", little=True) -> bytes:
    order = "<" if little else ">"
    return head(2, dim, little) + struct.pack(order + "I", len(points)) + coords(points, dim, little)


def polygon(rings, dim="xy", little=True) -> bytes:
    order = "<" if little else ">"
    out = head(3, dim, little) + struct.pack(order + "I", len(rings))
    for ring in rings:
        out += struct.pack(order + "I", len(ring)) + coords(ring, dim, little)
    return out


def multi(family: int, members, dim="xy", little=True) -> bytes:
    order = "<" if little else ">"
    return head(family, dim, little) + struct.pack(order + "I", len(members)) + b"".join(members)


def square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


EMPTY_POINT = (NAN, NAN)
SQUARE = square(0, 0, 2, 2)
HOLE = square(0.5, 0.5, 1, 1)

# (id, WKB or None): every family and EMPTY form; ids are unique.
GEOMS = [
    (1, point((1, 2))),
    (2, point(EMPTY_POINT)),
    (3, point((1, 2), "z")),
    (4, point(EMPTY_POINT, "z", rest=[NAN])),
    (5, point(EMPTY_POINT, "z", rest=[5.0])),
    (6, point(EMPTY_POINT, "m", rest=[NAN])),
    (7, point((1, 2), "zm", rest=[3.0, 4.0])),
    (8, point((3, 4), little=False)),
    (9, point(EMPTY_POINT, little=False)),
    (10, point((NAN, 1))),  # NaN X only: not EMPTY
    (11, line([])),
    (12, line([(0, 0), (1, 1)])),
    (13, line([(0, 0, 1), (1, 1, 2)], "z", little=False)),
    (14, polygon([])),
    (15, polygon([SQUARE])),
    (16, polygon([SQUARE, HOLE], "m")),
    (17, multi(4, [])),
    (18, multi(4, [point(EMPTY_POINT)])),
    (19, multi(4, [point(EMPTY_POINT), point((1, 2), little=False)])),
    (20, multi(4, [point(EMPTY_POINT, "z", rest=[NAN], little=False)], "z")),
    (21, multi(5, [])),
    (22, multi(5, [line([])])),
    (23, multi(5, [line([]), line([(0, 0), (1, 1)])], little=False)),
    (24, multi(6, [])),
    (25, multi(6, [polygon([])])),
    (26, multi(6, [polygon([SQUARE], little=False)])),
    (27, multi(7, [])),
    (28, multi(7, [point(EMPTY_POINT)])),
    (29, multi(7, [multi(7, [])])),
    (30, multi(7, [multi(7, [point(EMPTY_POINT)]), line([]), multi(6, [polygon([])])])),
    (31, multi(7, [point((1, 2))], little=False)),
    (32, multi(7, [multi(7, [multi(7, [multi(6, [polygon([SQUARE])])])])])),
    (33, multi(7, [point(EMPTY_POINT, "z", rest=[NAN], little=False)], "z")),
    (34, multi(7, [line([(0, 0, 9), (1, 1, 9)], "m"), polygon([], "m")], "m")),
    (35, multi(7, [multi(4, [], "zm"), line([], "zm", little=False)], "zm")),
    (36, multi(7, [multi(7, [], little=False), multi(5, [line([(0, 0), (2, 2)])])])),
    (37, None),
    (38, None),
    (39, multi(7, [multi(4, [point(EMPTY_POINT), point(EMPTY_POINT, little=False)])])),
    (40, polygon([SQUARE], "zm", little=False)),
]

# key, square or "empty" for POLYGON EMPTY or None for a NULL boundary
ZONES = [
    (1, (0, 0, 4, 4)),
    (2, (4, 0, 8, 4)),
    (3, None),
    (4, "empty"),
    (5, (0, 0, 1, 1)),
]

G = "ST_GeomFromWKB"
E = f"ST_IsEmpty({G}(geom))"

# name -> (sql, output kinds: b = Boolean, anything else as is,
#          whether its geoms input streams in chunks when a chunk size is set,
#          whether its ORDER BY is total, so rows compare in order)
CASES = {
    "every-family": (f"SELECT id, {E} AS e FROM geoms", "ib", True, False),
    "negated-and-null": (
        f"SELECT id, NOT {E} AS ne, {E} IS NULL AS n, geom IS NULL AS g FROM geoms",
        "ibbb", True, False,
    ),
    "filter-count": (
        f"SELECT count(*) AS n, count(geom) AS g FROM geoms WHERE {E}",
        "ii", True, False,
    ),
    "filter-rows": (
        f"SELECT id FROM geoms WHERE NOT {E} AND id > 3",
        "i", True, False,
    ),
    "group-key": (
        f"SELECT {E} AS e, count(*) AS n, min(id) AS lo FROM geoms GROUP BY 1",
        "bii", True, False,
    ),
    "order-key": (
        f"SELECT id, {E} AS e FROM geoms ORDER BY e NULLS FIRST, id DESC LIMIT 12",
        "ib", True, True,
    ),
    "aggregates": (
        f"SELECT bool_or({E}) AS o, bool_and({E}) AS a, count(geom) AS c,"
        f" sum(CASE WHEN {E} THEN 1 ELSE 0 END) AS s FROM geoms",
        "bbii", True, False,
    ),
    "case": (
        f"SELECT id, CASE WHEN {E} THEN 'empty' WHEN geom IS NULL THEN 'null'"
        f" ELSE 'shape' END AS k FROM geoms",
        "ii", True, False,
    ),
    "two-reads-equi-join": (
        f"SELECT a.id, ST_IsEmpty({G}(a.geom)) AS ea, ST_IsEmpty({G}(b.geom)) AS eb"
        f" FROM geoms a JOIN geoms b ON a.id = b.id WHERE a.id % 3 = 0",
        "ibb", False, False,
    ),
    "beside-a-predicate": (
        f"SELECT a.key, b.key AS other, ST_IsEmpty({G}(a.geom)) AS e FROM zns a JOIN zns b"
        f" ON a.key < b.key AND ST_Intersects({G}(a.geom), {G}(b.geom))",
        "iib", False, False,
    ),
}


def geoms_table() -> pa.Table:
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("geom", pa.binary())])
    return pa.Table.from_pylist([{"id": i, "geom": g} for i, g in GEOMS], schema=schema)


def zone_wkb(box) -> bytes | None:
    if box is None:
        return None
    if box == "empty":
        return polygon([])
    return polygon([square(*box)])


def zns_table() -> pa.Table:
    geo = json.dumps(
        {
            "version": GEO_VERSION,
            "primary_column": "geom",
            "columns": {"geom": {"encoding": "WKB", "geometry_types": ["Polygon"], "crs": None}},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    schema = pa.schema(
        [pa.field("key", pa.int64()), pa.field("geom", pa.binary())], metadata={b"geo": geo}
    )
    return pa.Table.from_pylist(
        [{"key": k, "geom": zone_wkb(box)} for k, box in ZONES], schema=schema
    )


FILES = {"geoms.parquet": geoms_table, "zns.parquet": zns_table}


def transport_inputs() -> dict[str, tuple[int, bytes | None]]:
    inputs = {f"original-{i}": (i, raw) for i, raw in GEOMS}
    inputs["nested-plp"] = (101, multi(7, [point((1, 2)), multi(7, [
        line([(0, 0), (1, 1)], little=False), polygon([SQUARE]),
        point(EMPTY_POINT), multi(7, [])])], little=False))
    for i, dim in enumerate(DIMS, 102):
        body = multi(7, [point((1, 2), dim, little=False), line([], dim), polygon([SQUARE], dim)], dim)
        code, = struct.unpack("<I", body[1:5])
        inputs[f"{dim}-srid4326"] = (i, body[:1] + struct.pack("<II", code | 0x20000000, 4326) + body[5:])
    inputs.update({
        "truncated-child": (106, multi(7, [point((1, 2))[:-1]])),
        "invalid-child-endian": (107, multi(7, [b"\x02" + point((1, 2))[1:]])),
        "wrong-multi-family": (108, multi(4, [line([(0, 0), (1, 1)])])),
        "too-few-line": (109, multi(7, [line([(1, 2)])])),
        "unclosed-ring": (110, multi(7, [polygon([[(0, 0), (1, 0), (1, 1), (0, 1)]])])),
        "mixed-axes": (111, multi(7, [point((1, 2), "z")])),
        "trailing-byte": (112, multi(7, [point((1, 2))]) + b"\x00"),
        "unknown-child-type": (113, multi(7, [b"\x01" + struct.pack("<I", 99)])),
        "count-missing-member": (114, multi(7, [])[:5] + struct.pack("<I", 1)),
        "embedded-srid": (115, multi(7, [b"\x01" + struct.pack("<II", 0x20000001, 3857)
                                      + coords([(1, 2)], "xy", True)])),
    })
    return inputs


TRANSPORT_ERRORS = {"truncated-child", "invalid-child-endian", "wrong-multi-family", "too-few-line",
                    "unclosed-ring", "mixed-axes", "unknown-child-type", "count-missing-member"}
SELECTIONS = {
    "exactly-one-collection": [1, 12, 15, 101, 37],
    "selected-reordered-duplicates": [101, 37, 101, 15, 1, 37],
    "typed-nested-empty": [27, 28, 29, 30, 35, 39, 2, 37],
    "axes-srid": [102, 103, 104, 105], "zero-result": [], "all-null": [37, 38, 37],
}
TRANSPORT_COLUMNS = [
    ("occurrence", "occurrence", "bigint"), ("id", "id", "bigint"),
    ("raw_hex", "encode(raw, 'hex')", "text"), ("is_null", "g IS NULL", "boolean"),
    ("empty", "ST_IsEmpty(g)", "boolean"), ("family", "ST_GeometryType(g)", "text"),
    ("axes", "ST_Zmflag(g)", "integer"), ("srid", "ST_SRID(g)", "integer"),
    ("ewkt", "ST_AsEWKT(g)", "text"),
    *[(f"{kind}_{order.lower()}", f"encode({function}(g, '{order}'), 'hex')", "text")
      for kind, function in (("ewkb", "ST_AsEWKB"), ("iso", "ST_AsBinary")) for order in ("NDR", "XDR")],
    ("num_geometries", "ST_NumGeometries(g)", "integer"),
    ("dump", "(SELECT jsonb_agg(jsonb_build_object('path', path, 'ewkb', "
     "encode(ST_AsEWKB(geom), 'hex')) ORDER BY path) FROM ST_Dump(g))", "jsonb"),
]


def transport_cases() -> dict[str, list[int]]:
    inputs = transport_inputs()
    ids = [i for i, _ in inputs.values()]
    if (not inputs or len(ids) != len(set(ids)) or set(inputs) & set(SELECTIONS)
            or not TRANSPORT_ERRORS <= inputs.keys()):
        raise ValueError("inconsistent transport source inventory")
    return {name: [i] for name, (i, _) in inputs.items()} | SELECTIONS


def transport_table() -> pa.Table:
    return pa.Table.from_pylist([{"name": name, "id": i, "raw": raw}
                                for name, (i, raw) in transport_inputs().items()], schema=pa.schema([
        pa.field("name", pa.string()), pa.field("id", pa.int64()), pa.field("raw", pa.binary())]))


def transport_query(ids: list[int]) -> str:
    raw = dict(transport_inputs().values())
    values = ",".join(f"({pos}::bigint,{i}::bigint,{_bytea(raw[i])}::bytea)" for pos, i in enumerate(ids))
    domain = f"(VALUES {values})" if ids else "(SELECT 0::bigint, 0::bigint, NULL::bytea WHERE false)"
    projection = ", ".join(f"({expression})::{kind} AS {name}" for name, expression, kind in TRANSPORT_COLUMNS)
    return (f"SELECT {projection} FROM (SELECT occurrence, id, raw, ST_GeomFromEWKB(raw) AS g "
            f"FROM {domain} AS input(occurrence,id,raw)) AS decoded ORDER BY occurrence")


def _json(value) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()


def _parquet(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="NONE")
    return sink.getvalue().to_pybytes()


def capture_sql() -> str:
    """The capture SQL, in order: the load, each case's query, then each transport case's
    column description and query."""
    return "\n".join([_load_sql(), *(_statement(sql) for sql, *_ in CASES.values()),
                      *(text for ids in transport_cases().values()
                        for text in (transport_query(ids) + "\n\\gdesc\n", transport_query(ids) + ";"))]) + "\n"


def _payload_names() -> set[str]:
    return {*FILES, *(f"{name}.{suffix}" for name in CASES for suffix in ("sql", "tsv")),
            "transport-inputs.parquet", "transport-records.json", "transport.sql"}


def _associations() -> dict[str, dict]:
    queries = [f"{name}.sql" for name in CASES]
    links = {name: {"inputs": list(FILES), "queries": queries} for name in FILES}
    links.update({f"{name}.{suffix}": {"inputs": list(FILES), "queries": [f"{name}.sql"]}
                  for name in CASES for suffix in ("sql", "tsv")})
    return links | {name: {"inputs": ["transport-inputs.parquet"], "queries": ["transport.sql"]}
                    for name in _payload_names() - links.keys()}


def _rendered() -> dict[str, bytes]:
    """The stored queries the generator renders without the reference."""
    return {f"{name}.sql": (query + "\n").encode() for name, (query, _, _, _) in CASES.items()}


def check_capture() -> None:
    manifest_cases.check(FIXTURE / "manifest.json", manifest_sets()[FIXTURE])
    manifest = json.loads((FIXTURE / "manifest.json").read_bytes())
    oracle_manifest.check(FIXTURE, manifest, names=_payload_names(), rendered=_rendered(),
                          tables={name: table() for name, table in
                                  {**FILES, "transport-inputs.parquet": transport_table}.items()},
                          capture=capture_sql())
    if oracle_manifest.stored(FIXTURE) != _payload_names():
        raise SystemExit("capture payload inventory differs from source")
    if manifest["associations"] != _associations():
        raise SystemExit("payload input/query associations differ from source")
    provenance = manifest["provenance"]
    producer = provenance.get("producer")
    if (set(provenance) != {"producer", "inputs", "queries", "outcomes"} or not isinstance(producer, dict)
            or set(producer) != {"python", "pyarrow"}
            or not all(isinstance(value, str) and value for value in producer.values())):
        raise SystemExit("capture lacks typed producer observations")
    associations = {"inputs": "transport-inputs.parquet", "queries": "transport.sql",
                    "outcomes": "transport-records.json"}
    if any(provenance[key] != value for key, value in associations.items()):
        raise SystemExit("capture payload provenance associations differ")
    if manifest["generator"] != "tools/wkb_emptiness_file_fixture.py":
        raise SystemExit("capture generator differs")
    if _json(manifest["cases"]) != _json([{"name": name, "streams": streams, "ordered": ordered}
                                          for name, (_, _, streams, ordered) in CASES.items()]):
        raise SystemExit("manifest cases differ from source")
    if manifest["transport_cases"] != [{"name": name, "ids": ids} for name, ids in transport_cases().items()]:
        raise SystemExit("manifest occurrence domains differ from source")
    records = json.loads((FIXTURE / "transport-records.json").read_bytes())
    if [r["name"] for r in records] != list(transport_cases()):
        raise SystemExit("transport records differ from source inventory")
    schema = [[name, kind] for name, _, kind in TRANSPORT_COLUMNS]
    raw = dict(transport_inputs().values())
    for record in records:
        name = record["name"]
        ids = transport_cases()[name]
        if record["ids"] != ids or record["sql"] != transport_query(ids) or record["schema"] != schema:
            raise SystemExit(f"{name}: query/domain/schema differs from source")
        error = name in TRANSPORT_ERRORS
        if record["outcome"] != ("reference_error" if error else "rows"):
            raise SystemExit(f"{name}: missing or inconsistent typed outcome")
        if error:
            if (record["rows"] or not re.fullmatch(r"[0-9A-Z]{5}", record["sqlstate"])
                    or record["sqlstate"] == "00000" or not isinstance(record["message"], str)
                    or not record["message"]):
                raise SystemExit(f"{name}: incomplete reference error")
            continue
        if record["sqlstate"] != "00000" or record["message"] is not None or len(record["rows"]) != len(ids):
            raise SystemExit(f"{name}: success outcome/domain differs")
        for pos, (i, row) in enumerate(zip(ids, record["rows"])):
            prefix = [str(pos), str(i), None if raw[i] is None else raw[i].hex(), "t" if raw[i] is None else "f"]
            if len(row) != len(schema) or row[:4] != prefix:
                raise SystemExit(f"{name}: occurrence/raw/NULL association differs")
            for (column, kind), value in zip(schema, row):
                if value is not None and (not isinstance(value, str)
                                          or kind == "boolean" and value not in ("t", "f")):
                    raise SystemExit(f"{name}: untyped {column} cell")
                if value is not None and kind in ("bigint", "integer"):
                    int(value)
                if value is not None and kind == "jsonb":
                    json.loads(value)
            if raw[i] is None and any(value is not None for value in row[4:]):
                raise SystemExit(f"{name}: NULL geometry carries reference fields")
            if raw[i] is not None:
                if any(value is None for value in row[4:14]):
                    raise SystemExit(f"{name}: missing canonical geometry/facts")
                for value in row[9:13]:
                    if not bytes.fromhex(value):
                        raise SystemExit(f"{name}: missing canonical geometry bytes")
    sql = (";\n".join(record["sql"] for record in records) + ";\n").encode()
    if (FIXTURE / "transport.sql").read_bytes() != sql:
        raise SystemExit("transport SQL differs from captured queries")


def _bytea(value: bytes | None) -> str:
    return "NULL" if value is None else f"decode('{value.hex()}', 'hex')"


def _load_sql() -> str:
    geoms = ",".join(f"({i}, {_bytea(g)})" for i, g in GEOMS)
    zns = ",".join(f"({k}, {_bytea(zone_wkb(box))})" for k, box in ZONES)
    return (
        f"CREATE SCHEMA {SCHEMA};"
        f" CREATE TABLE {SCHEMA}.geoms (id bigint, geom bytea);"
        f" CREATE TABLE {SCHEMA}.zns (key bigint, geom bytea);"
        f" INSERT INTO {SCHEMA}.geoms VALUES {geoms};"
        f" INSERT INTO {SCHEMA}.zns VALUES {zns};"
    )


def _statement(sql: str) -> str:
    return f"SET search_path = {SCHEMA}, public;\n{sql};"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and their manifest list names, in corpus order."""
    return {FIXTURE: {"cases": list(CASES), "transport_cases": list(transport_cases())}}
