#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the region-pair families local-file fixture.

Owns crates/execution/tests/fixtures/region-pair-families. Expected
rows are pinned SQL captures checked against the independent stage pair model;
documented divergences instead store the local contract's expected TSV rows.
check validates retained inputs, SQL, identity and hashes offline.

    uv run python tools/region_pair_families_file_fixture.py check

`resident-subset` writes the resident subset of point-polygon.parquet and its
record, and `check-resident-subset` checks them; neither runs a reference query.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "backends/cudf/tests/fixtures/stage_oracle"
FIXTURE = ROOT / "crates/execution/tests/fixtures/region-pair-families"
sys.path.insert(0, str(ORACLE))

import oracle_pair_cases as pairs  # noqa: E402
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402

SCHEMA = "region_pair_families"
GEO_VERSION = "1.1.0"
REGION_TYPES = ["LineString", "Polygon", "MultiPolygon"]
RESIDENT_KEYS = (2, 8, 12, 13, 14)
RESIDENT_INPUT = "point-polygon-resident.parquet"
RESIDENT_MANIFEST = "point-polygon-resident-input.json"

# A column mixing Points with LineString, Polygon and MultiPolygon rows. A
# Point intersects an equal Point (-0 equals 0), a LineString it lies on and
# a polygon it is not outside of (boundary included, hole interior
# excluded); every area of a Point is 0, as is its overlap with anything.
POINT_POLYGON = [
    ("P", 1, pairs.pt(1, 1), 0.0),                                  # inside Q
    ("Q", 2, pairs.poly(pairs.sq(0, 0, 4, 4)), 16.0),
    ("B", 3, pairs.pt(4, 2), 0.0),                                  # on Q's edge
    ("C", 4, pairs.pt(0, 0), 0.0),                                  # Q's corner, L's end
    ("D", 5, pairs.pt(1, 1), 0.0),                                  # equal to P
    ("E", 6, pairs.pt(-0.0, 0.0), 0.0),                             # equal to C
    ("L", 7, pairs.line((0, 0), (-3, -3)), 0.0),                    # touches Q's corner
    ("H", 8, pairs.poly(pairs.sq(10, 0, 20, 10), pairs.sq(12, 2, 18, 8)), 64.0),
    ("I", 9, pairs.pt(15, 5), 0.0),                                 # in H's hole
    ("J", 10, pairs.pt(12, 5), 0.0),                                # on H's hole ring
    ("K", 11, pairs.pt(11, 1), 0.0),                                # inside H
    ("M", 12, pairs.multi([pairs.sq(30, 0, 31, 1)], [pairs.sq(3, 3, 5, 5)]), 5.0),
    ("N", 13, None, None),
    ("X", 14, pairs.EMPTY_PT, 0.0),                                 # EMPTY never intersects
    ("Y", 15, pairs.pt(-2, -2), 0.0),                               # on L
    ("Z", None, pairs.pt(1, 1), 0.0),                               # NULL key never pairs
]
POINT_POLYGON_OVERLAP = {
    ("P", "Q"): 0.0, ("P", "D"): 0.0, ("Q", "B"): 0.0, ("Q", "C"): 0.0, ("Q", "D"): 0.0,
    ("Q", "E"): 0.0, ("Q", "L"): 0.0, ("Q", "M"): 1.0, ("C", "E"): 0.0, ("C", "L"): 0.0,
    ("E", "L"): 0.0, ("H", "J"): 0.0, ("H", "K"): 0.0, ("L", "Y"): 0.0,
}


def point_polygon_overlap(la, lb):
    return POINT_POLYGON_OVERLAP.get((la, lb), POINT_POLYGON_OVERLAP.get((lb, la)))


# file -> (oracle rows (label, key, geometry, ...), declared GeoParquet types or None)
FILES = {
    "points.parquet": (pairs.PP_BLDG_POINTS, None),
    "points-declared.parquet": (pairs.PP_BLDG_POINTS, ["Point"]),
    "mixed.parquet": (pairs.PP_BLDG_MIXED, None),
    "mixed-declared.parquet": (pairs.PP_BLDG_MIXED, REGION_TYPES),
    "zero-length.parquet": (pairs.PP_BLDG_ZERO, None),
    "point-polygon.parquet": (POINT_POLYGON, None),
    "point-polygon-declared.parquet": (POINT_POLYGON, ["Point", "Polygon", "MultiPolygon", "LineString"]),
}

Q9_SQL = (ROOT / "crates/execution/tests/fixtures/spatialbench-q9/q9.sql").read_text()
# Not SpatialBench-shaped: `<>`, the overlap only, Intersects arguments
# swapped, inline decodes; compared as a bag.
NEQ_SQL = """SELECT l.b_buildingkey AS a, r.b_buildingkey AS b,
       ST_Area(ST_Intersection(ST_GeomFromWKB(l.b_boundary), ST_GeomFromWKB(r.b_boundary))) AS overlap
FROM building l JOIN building r
  ON l.b_buildingkey <> r.b_buildingkey
 AND ST_Intersects(ST_GeomFromWKB(r.b_boundary), ST_GeomFromWKB(l.b_boundary))
"""
SQL = {"q9.sql": Q9_SQL, "neq-overlap.sql": NEQ_SQL}

# (name, file, sql, oracle model rows or None)
def _q9(rows, overlap):
    return pairs.m.order_by(pairs.with_iou(pairs.q9_pairs(rows, overlap)), *pairs.Q9_KEYS, limit=100)


def _neq(rows, overlap):
    return [(p[0], p[1], p[4]) for p in pairs.q9_pairs(rows, overlap, "<>")]


ZERO = pairs.zero_overlap(pairs.PP_BLDG_ZERO_OVERLAP)
SUCCESS = [
    ("points-q9", "points.parquet", "q9.sql", "iiffff", True,
     _q9(pairs.PP_BLDG_POINTS, pairs.points_overlap), None),
    ("points-declared-q9", "points-declared.parquet", "q9.sql", "iiffff", True,
     _q9(pairs.PP_BLDG_POINTS, pairs.points_overlap), None),
    ("points-neq", "points.parquet", "neq-overlap.sql", "iif", False,
     _neq(pairs.PP_BLDG_POINTS, pairs.points_overlap), None),
    ("mixed-q9", "mixed.parquet", "q9.sql", "iiffff", True,
     _q9(pairs.PP_BLDG_MIXED, pairs.mixed_overlap), None),
    ("mixed-declared-q9", "mixed-declared.parquet", "q9.sql", "iiffff", True,
     _q9(pairs.PP_BLDG_MIXED, pairs.mixed_overlap), None),
    ("mixed-neq", "mixed.parquet", "neq-overlap.sql", "iif", False,
     _neq(pairs.PP_BLDG_MIXED, pairs.mixed_overlap), None),
    ("point-polygon-q9", "point-polygon.parquet", "q9.sql", "iiffff", True,
     _q9(POINT_POLYGON, point_polygon_overlap), None),
    ("point-polygon-declared-q9", "point-polygon-declared.parquet", "q9.sql", "iiffff", True,
     _q9(POINT_POLYGON, point_polygon_overlap), None),
    ("point-polygon-neq", "point-polygon.parquet", "neq-overlap.sql", "iif", False,
     _neq(POINT_POLYGON, point_polygon_overlap), None),
    ("zero-length-q9", "zero-length.parquet", "q9.sql", "iiffff", True,
     _q9(pairs.PP_BLDG_ZERO, ZERO), None),
]


def _geo(types: list[str]) -> bytes:
    column = {"encoding": "WKB", "geometry_types": types, "crs": None}
    return json.dumps(
        {"version": GEO_VERSION, "primary_column": "b_boundary", "columns": {"b_boundary": column}},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _table(rows, declared) -> pa.Table:
    schema = pa.schema(
        [pa.field("b_buildingkey", pa.int64()), pa.field("b_boundary", pa.binary())],
        metadata={b"geo": _geo(declared)} if declared else None,
    )
    data = [
        {
            "b_buildingkey": key,
            "b_boundary": None if geometry is None else bytes.fromhex(pairs.wkb(geometry)),
        }
        for _, key, geometry, *_ in rows
    ]
    return pa.Table.from_pylist(data, schema=schema)


def _load_sql(file: str) -> str:
    rows, _ = FILES[file]
    values = ",".join(
        "({}, {})".format(
            "NULL" if key is None else key,
            "NULL" if geometry is None else f"decode('{pairs.wkb(geometry)}', 'hex')",
        )
        for _, key, geometry, *_ in rows
    )
    return (
        f"CREATE SCHEMA {SCHEMA};"
        f" CREATE TABLE {SCHEMA}.building (b_buildingkey bigint, b_boundary bytea);"
        f" INSERT INTO {SCHEMA}.building VALUES {values};"
    )


def _statement(sql: str) -> str:
    return f"SET search_path = {SCHEMA}, public; SET extra_float_digits = 1;\n{sql};"


def capture_sql() -> str:
    """The recorded capture SQL, which the manifest's `capture_sha256` pins: for each success case, in
    order, the load of its table, then its query, whose rows must agree with the recorded result."""
    return "\n".join(text for _, file, sql, *_ in SUCCESS
                     for text in (_load_sql(file), _statement(SQL[sql]))) + "\n"


def _tsv(rows) -> str:
    def cell(value):
        if value is None:
            return "NULL"
        return repr(value) if isinstance(value, float) else str(value)

    return "".join("\t".join(cell(v) for v in row) + "\n" for row in rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resident_subset(*, check: bool) -> None:
    """Write or verify the resident subset of point-polygon.parquet and its record, a fixture derived from
    the stored source files (tools/oracle_manifest.py `derived_from`); run no reference query."""
    sources = ["point-polygon.parquet", "point-polygon-neq.tsv", "neq-overlap.sql"]
    source = pq.read_table(FIXTURE / sources[0])
    subset = source.filter(pa.array([key in RESIDENT_KEYS for key in source["b_buildingkey"].to_pylist()]))
    if subset.num_rows == 0:
        raise SystemExit("resident subset selected no rows")
    path = FIXTURE / RESIDENT_INPUT
    if check:
        if not pq.read_table(path).equals(subset, check_metadata=True):
            raise SystemExit("resident subset differs from the unchanged source rows/schema")
    else:
        pq.write_table(subset, path, compression="NONE")
    provenance = {
        "generator": "tools/region_pair_families_file_fixture.py",
        "mode": "resident-subset",
        "derived_from": oracle_manifest.input_digests(
            (FIXTURE / name).relative_to(ROOT).as_posix() for name in sources),
        "resident_keys": list(RESIDENT_KEYS),
        "sha256": {RESIDENT_INPUT: _sha256(path)},
    }
    manifest = FIXTURE / RESIDENT_MANIFEST
    if check:
        if json.loads(manifest.read_text()) != provenance:
            raise SystemExit("resident subset provenance differs")
    else:
        manifest.write_text(json.dumps(provenance, indent=1, sort_keys=True) + "\n")
    print(f"{'checked' if check else 'wrote'} {RESIDENT_INPUT}: unchanged source subset; no reference execution")


def _static() -> dict[str, bytes]:
    """The SQL and expected-rows files the generator renders."""
    return {**{sql_name: sql.encode() for sql_name, sql in SQL.items()},
            **{f"{name}.tsv": _tsv(expect).encode() for name, _, _, _, _, expect, _ in SUCCESS}}


def _fields() -> dict:
    """The manifest's fields but `reference` and `sha256`."""
    return {
        "generator": "tools/region_pair_families_file_fixture.py",
        "cases": [
            {"name": name, "table": file, "sql": sql, "ordered": ordered, "types": types,
             "expected": f"{name}.tsv", "postgis_differs": postgis is not None}
            for name, file, sql, types, ordered, _, postgis in SUCCESS
        ],
    }


def _stored() -> set[str]:
    """The files the manifest records: every file of the fixture but the manifest."""
    return oracle_manifest.stored(FIXTURE)


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and their manifest list names, in corpus order."""
    return {FIXTURE: {"cases": [success[0] for success in SUCCESS]}}


def check_fixture() -> None:
    manifest_cases.check(FIXTURE / "manifest.json", manifest_sets()[FIXTURE])
    oracle_manifest.check(FIXTURE, json.loads((FIXTURE / "manifest.json").read_text()), names=_stored(),
                          rendered=_static(), fields=_fields(), capture=capture_sql())
    for file, (rows, declared) in FILES.items():
        oracle_manifest.check_table(file, pq.read_table(FIXTURE / file), _table(rows, declared))
    resident_subset(check=True)
    print(f"{FIXTURE.name}: {len(SUCCESS)} cases ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check", "resident-subset", "check-resident-subset"])
    args = parser.parse_args()
    if args.mode == "check":
        check_fixture()
    else:
        resident_subset(check=args.mode == "check-resident-subset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
