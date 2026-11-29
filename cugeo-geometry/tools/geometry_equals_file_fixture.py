#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the ST_Equals local-file fixture.

Owns crates/execution/tests/fixtures/geometry-equals: the Parquet
inputs (`pairs`: an Int64 id and two WKB columns of Points, LineStrings,
Polygons with holes and MultiPolygons, equal up to ring start, orientation,
repeated and collinear vertices, hole and part order, beside unequal, EMPTY
and NULL rows; `points`, Points only; `clips`, polygonal rows and their
clips by a square, as polygons, a line and EMPTY; `multis`, a MultiPoint;
`invalid`, a self-crossing polygon against an identical copy, its rotated
and reversed rings and its valid split, and MultiPolygons with an edge
shared by two parts; `nonfinite`, Points with NaN and infinite ordinates),
each case's SQL (`<case>.sql`), and the pinned PostGIS's answer to it: its
rows (`<case>.tsv`, one tab-separated line per row, sorted, Booleans as
`true`/`false`, NULL as `\\N`) or, for a case with an `error`, PostgreSQL's
error (`generate.error_case`'s record). A case with a `refusal` is one cuGeo
refuses as a missing capability (a MultiPoint operand, Points with NaN or
infinite ordinates) where PostGIS answers;
a case with `differences` lists rows where cuGeo answers otherwise, each with
its documented reason.

The answers come from `capture_sql()` run on the pinned reference
(tests/fixtures/reference-environment.json) in a private scratch database,
outside the tree; `check` reads the fixture only: the reference identity,
the sha256 of every stored file and of the capture SQL
(tools/oracle_manifest.py), and the inputs, SQL and case records against
this generator.

Does not own: the WKB encoders (tools/wkb_emptiness_file_fixture.py) or the
live test (crates/execution/tests/live/geometry_equals_live.rs).

    uv run --group benchmark python tools/geometry_equals_file_fixture.py check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa

import manifest_cases
import oracle_manifest
import wkb_emptiness_file_fixture as wkb

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/execution/tests/fixtures/geometry-equals"
GENERATOR = "tools/geometry_equals_file_fixture.py"


def rotated(ring, by):
    """The closed `ring` started at its vertex `by`."""
    open_ring = ring[:-1]
    start = open_ring[by:] + open_ring[:by]
    return start + start[:1]


def polygon(*rings):
    return wkb.polygon(list(rings))


def multipolygon(*parts):
    return wkb.multi(6, list(parts))


RECT = wkb.square(0, 0, 4, 3)
FRAME = wkb.square(0, 0, 10, 10)
HOLE_A = [(1, 1), (1, 2), (2, 2), (2, 1), (1, 1)]
HOLE_B = [(5, 5), (5, 6), (6, 6), (6, 5), (5, 5)]
FOOTPRINT = [
    (-71.1776585052917, 42.3902909739571),
    (-71.1776820268866, 42.3903701743239),
    (-71.1776063012595, 42.3903825660754),
    (-71.1775826583081, 42.3903033653531),
    (-71.1776585052917, 42.3902909739571),
]
TRIANGLE = [(0, 0), (4, 0), (4, 3), (0, 0)]
EMPTY_POLYGON = polygon()

# (id, a, b): WKB or None.
PAIRS = [
    (1, polygon(RECT), polygon(rotated(RECT, 2))),
    (2, polygon(RECT), polygon(list(reversed(RECT)))),
    (3, polygon([(0, 0), (4, 0), (4, 0), (4, 3), (0, 3), (0, 0)]), polygon(RECT)),
    (4, polygon([(0, 0), (2, 0), (4, 0), (4, 3), (0, 3), (0, 0)]), polygon(RECT)),
    (5, polygon(RECT), polygon(wkb.square(0, 0, 4, 4))),
    (6, polygon(FRAME, HOLE_A, HOLE_B), polygon(rotated(FRAME, 1), HOLE_B, list(reversed(HOLE_A)))),
    (7, polygon(FRAME, HOLE_A), polygon(FRAME)),
    (8, multipolygon(polygon(wkb.square(0, 0, 1, 1)), polygon(wkb.square(3, 3, 5, 5))),
     multipolygon(polygon(rotated(wkb.square(3, 3, 5, 5), 3)), polygon(wkb.square(0, 0, 1, 1)))),
    (9, multipolygon(EMPTY_POLYGON, polygon(TRIANGLE)), polygon(rotated(TRIANGLE, 1))),
    (10, multipolygon(polygon(RECT)), polygon(RECT)),
    (11, wkb.line([(0, 0), (3, 4), (3, 8)]), wkb.line([(3, 8), (3, 4), (0, 0)])),
    (12, wkb.line([(0, 0), (2, 0)]), wkb.line([(0, 0), (1, 0), (2, 0)])),
    (13, wkb.line([(0, 0), (2, 0)]), wkb.line([(0, 0), (2, 1)])),
    (14, wkb.line(TRIANGLE), wkb.line(rotated(TRIANGLE, 1))),
    (15, polygon(TRIANGLE), wkb.line(TRIANGLE)),
    (16, wkb.point((1, 2)), wkb.point((1, 2))),
    (17, wkb.point((-0.0, 0)), wkb.point((0, 0))),
    (18, wkb.point((1, 2)), wkb.point((2, 1))),
    (19, wkb.point((0, 0)), polygon(RECT)),
    (20, wkb.point((1, 1)), wkb.line([(1, 1), (1, 1)])),
    (21, wkb.line([(0, 0), (4, 0)]), polygon(RECT)),
    (22, wkb.point(wkb.EMPTY_POINT), EMPTY_POLYGON),
    (23, wkb.line([]), wkb.point(wkb.EMPTY_POINT)),
    (24, wkb.point(wkb.EMPTY_POINT), wkb.point((0, 0))),
    (25, polygon(RECT), EMPTY_POLYGON),
    (26, None, polygon(RECT)),
    (27, polygon(RECT), None),
    (28, None, None),
    (29, wkb.point(wkb.EMPTY_POINT), None),
    (30, polygon(FOOTPRINT), polygon(rotated(FOOTPRINT[:2] + FOOTPRINT[1:], 3))),
    (31, wkb.multi(6, []), wkb.point(wkb.EMPTY_POINT)),
    (32, polygon(FOOTPRINT), polygon([(x + 1e-9, y) for x, y in FOOTPRINT])),
]

POINTS = [
    (1, wkb.point((1, 2)), wkb.point((1, 2))),
    (2, wkb.point((1, 2)), wkb.point((1, 2.5))),
    (3, wkb.point((-0.0, -0.0)), wkb.point((0, 0))),
    (4, wkb.point(wkb.EMPTY_POINT), wkb.point(wkb.EMPTY_POINT)),
    (5, wkb.point(wkb.EMPTY_POINT), wkb.point((1, 2))),
    (6, None, wkb.point((1, 2))),
    (7, wkb.point((1, 2)), None),
    (8, wkb.point((-71.1776585052917, 42.3902909739571)), wkb.point((-71.1776585052917, 42.3902909739571))),
]

CLIP = "ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))')"
CLIPS = [
    (1, polygon(wkb.square(2, 2, 6, 6)), polygon(rotated(wkb.square(2, 2, 4, 4), 2))),
    (2, polygon(wkb.square(1, 1, 3, 3)), polygon(list(reversed(wkb.square(1, 1, 3, 3))))),
    (3, polygon(wkb.square(5, 5, 6, 6)), EMPTY_POLYGON),
    (4, polygon(wkb.square(2, 2, 6, 6)), polygon(wkb.square(2, 2, 6, 6))),
    (5, multipolygon(polygon(wkb.square(-1, -1, 1, 1)), polygon(wkb.square(3, 3, 5, 5))),
     multipolygon(polygon(wkb.square(3, 3, 4, 4)), polygon(rotated(wkb.square(0, 0, 1, 1), 1)))),
    (6, None, polygon(wkb.square(2, 2, 4, 4))),
    (7, polygon(wkb.square(2, 2, 6, 6)), None),
    (8, polygon(wkb.square(4, 0, 6, 2)), wkb.line([(4, 2), (4, 0)])),
    (9, polygon(wkb.square(4, 0, 6, 2)), EMPTY_POLYGON),
]

MULTIS = [
    (1, wkb.multi(4, [wkb.point((1, 2)), wkb.point((1, 2))]), wkb.point((1, 2))),
]

CROSSED = [(0, 0), (10, 10), (10, 0), (0, 10), (0, 0)]
# Invalid polygons: equal when identical, else as PostGIS's relate answers.
INVALID = [
    (1, polygon(CROSSED), polygon(CROSSED)),
    (2, polygon(CROSSED), polygon(rotated(CROSSED, 1))),
    (3, polygon(CROSSED), polygon(list(reversed(CROSSED)))),
    (4, polygon(CROSSED), multipolygon(polygon([(0, 0), (5, 5), (0, 10), (0, 0)]),
                                       polygon([(5, 5), (10, 10), (10, 0), (5, 5)]))),
    (5, multipolygon(polygon(wkb.square(0, 0, 1, 1)), polygon(wkb.square(1, 0, 2, 1))),
     polygon(wkb.square(0, 0, 2, 1))),
    (6, multipolygon(polygon(wkb.square(0, 0, 1, 1)), polygon(wkb.square(1, 0, 2, 1))),
     multipolygon(polygon(wkb.square(0, 0, 1, 1)), polygon(wkb.square(1, 0, 2, 1)))),
]

NONFINITE = [
    (1, wkb.point((float("nan"), 1)), wkb.point((float("nan"), 1))),
    (2, wkb.point((float("inf"), 1)), wkb.point((float("inf"), 1))),
    (3, wkb.point((1, float("-inf"))), wkb.point((1, 2))),
]

TABLES = {"pairs": PAIRS, "points": POINTS, "clips": CLIPS, "multis": MULTIS,
          "invalid": INVALID, "nonfinite": NONFINITE}

EQUALS = "ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(b))"
MIXED_SRID = "ST_Equals(ST_SetSRID(ST_GeomFromWKB(a), 4326), ST_GeomFromWKB(b))"
MIXED_SRID_ERROR = {
    "code": "CUGEO_GEOMETRY_CUDF_MIXED_SRID", "sqlstate": "XX000", "divergence": None,
    "expect": "ST_Equals: Operation on mixed SRID geometries",
}
MULTIPOINT_REFUSAL = {"code": "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE", "reason": "unsupported geometry family MultiPoint"}
NONFINITE_REFUSAL = {"code": "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH", "reason": "has NaN or infinite X or Y"}
EMPTY_IDS = "(22, 23, 31)"
NULL_A_IDS = "(26, 28)"

# name -> (SQL, error, refusal)
CASES = {
    "pairs": (f"SELECT id, {EQUALS} AS e FROM pairs", None, None),
    "pairs-swapped": ("SELECT id, ST_Equals(ST_GeomFromWKB(b), ST_GeomFromWKB(a)) AS e FROM pairs",
                      None, None),
    "pairs-filter": (f"SELECT id FROM pairs WHERE {EQUALS}", None, None),
    "pairs-not": (f"SELECT id FROM pairs WHERE NOT {EQUALS}", None, None),
    "pairs-grouped": (f"SELECT {EQUALS} AS e, count(*) AS n FROM pairs GROUP BY 1", None, None),
    "pairs-case": (f"SELECT id, CASE WHEN id % 2 = 0 THEN {EQUALS} END AS e FROM pairs", None, None),
    "pairs-constant-polygon": (
        "SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromText('POLYGON((0 3,4 3,4 0,0 0,0 3))')) AS e"
        " FROM pairs", None, None),
    "pairs-constant-point-first": (
        "SELECT id, ST_Equals(ST_GeomFromText('POINT(1 2)'), ST_GeomFromWKB(b)) AS e FROM pairs",
        None, None),
    "points": (f"SELECT id, {EQUALS} AS e FROM points", None, None),
    "points-constant": (
        "SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromText('POINT(1 2)')) AS e FROM points",
        None, None),
    "clips": (f"SELECT id, ST_Equals(ST_Intersection(ST_GeomFromWKB(a), {CLIP}), ST_GeomFromWKB(b)) AS e"
              " FROM clips", None, None),
    "join": ("SELECT p.id AS pair, q.id AS point FROM pairs p JOIN points q"
             " ON ST_Equals(ST_GeomFromWKB(p.a), ST_GeomFromWKB(q.b))", None, None),
    "mixed-srid": (f"SELECT id, {MIXED_SRID} AS e FROM pairs", MIXED_SRID_ERROR, None),
    "mixed-srid-empty": (f"SELECT id, {MIXED_SRID} AS e FROM pairs WHERE id IN {EMPTY_IDS}",
                         MIXED_SRID_ERROR, None),
    "mixed-srid-null": (f"SELECT id, {MIXED_SRID} AS e FROM pairs WHERE id IN {NULL_A_IDS}", None, None),
    "multipoint": (f"SELECT id, {EQUALS} AS e FROM multis", None, MULTIPOINT_REFUSAL),
    "invalid": (f"SELECT id, {EQUALS} AS e FROM invalid", None, None),
    "invalid-self": ("SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(a)) AS e FROM invalid",
                     None, None),
    "nonfinite": (f"SELECT id, {EQUALS} AS e FROM nonfinite", None, NONFINITE_REFUSAL),
}


def table(rows) -> pa.Table:
    ids, a, b = zip(*rows)
    return pa.table({"id": pa.array(ids, pa.int64()), "a": pa.array(a, pa.binary()),
                     "b": pa.array(b, pa.binary())})


def _bytea(value: bytes | None) -> str:
    return "NULL" if value is None else f"'\\x{value.hex()}'::bytea"


def load_sql() -> str:
    """The statements that create and fill every input table."""
    return "".join(
        f"CREATE TABLE {name} (id bigint, a bytea, b bytea);"
        f" INSERT INTO {name} VALUES {','.join(f'({i}, {_bytea(x)}, {_bytea(y)})' for i, x, y in rows)};\n"
        for name, rows in TABLES.items())


def capture_sql() -> str:
    """The SQL the capture sends, in order: the loads, then each case's query."""
    return load_sql() + "".join(sql + ";\n" for sql, _, _ in CASES.values())


def sql_files() -> dict[str, bytes]:
    return {f"{name}.sql": (sql + "\n").encode() for name, (sql, _, _) in CASES.items()}


# Rows where cuGeo's answer differs from PostGIS's on purpose, by case: the
# PostGIS row, cuGeo's row and the documented reason.
DIFFERENCES = {
    "invalid": [{
        "postgis": "5\ttrue", "cugeo": "5\tfalse",
        "reason": "ST_Covers of MultiPolygon parts that share an edge "
                  "(docs/site/guide/explanation/why-a-geometry-can-have-bounds-and-still-fail-a-predicate.md, Coincident edges)",
    }],
}


def case_records(errors: dict[str, dict]) -> list[dict]:
    """The manifest's case list; `errors` maps an error case to its stored record."""
    return [{"name": name, "error": errors.get(name) if error else None, "refusal": refusal,
             **({"differences": DIFFERENCES[name]} if name in DIFFERENCES else {})}
            for name, (_, error, refusal) in CASES.items()]


def stored_names() -> list[str]:
    return [*(f"{name}.parquet" for name in TABLES), *sql_files(),
            *(f"{name}.tsv" for name, (_, error, _) in CASES.items() if error is None)]


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": list(CASES)}}


def check() -> None:
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    manifest_cases.check(FIXTURE / "manifest.json", manifest_sets()[FIXTURE])
    errors = {case["name"]: case["error"] for case in manifest["cases"]}
    for name, (_, error, _) in CASES.items():
        recorded = errors[name]
        if (error is None) != (recorded is None) or (error is not None and (
                {key: recorded[key] for key in ("code", "sqlstate", "divergence")}
                != {key: error[key] for key in ("code", "sqlstate", "divergence")}
                or error["expect"] not in recorded["postgresql"]["message"])):
            raise oracle_manifest.StoredOracleError(f"rendered files: {name}'s error differs from the generator")
    oracle_manifest.check(FIXTURE, manifest, names=stored_names(), rendered=sql_files(),
                          tables={f"{name}.parquet": table(rows) for name, rows in TABLES.items()},
                          fields={"generator": GENERATOR, "cases": case_records(errors)},
                          capture=capture_sql())
    print(f"{FIXTURE.name}: {len(CASES)} cases match their stored reference answers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check"])
    parser.parse_args()
    check()


if __name__ == "__main__":
    main()
