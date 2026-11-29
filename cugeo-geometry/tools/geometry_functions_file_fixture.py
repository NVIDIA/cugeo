#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the per-row geometry function local-file fixture.

`grading` updates only comparison metadata from sealed answers offline.

Owns crates/execution/tests/fixtures/geometry-functions inputs, SQL
and independent pinned SQL answers. case_verdicts records CTAS types/errors;
statement_typmod is statement Describe and can differ after planning.
geometry-functions-retained owns captured Buffer statements and 60
projections of them over a registered Point table and the Parquet files
retained_wkb and retained_none: Boolean demand rows, geometry CASE rows and
the Buffer-style projections (round styles, the invalid style on demanded
rows only, strict NULL operands, filters, schemas). The first cell of an
expected row is the id of the input row read; a Buffer cell is the capture's
EWKB, compared by the BUFFER tolerance when nonempty; a `y` cell is the
PostgreSQL name (pg_typeof) of the projected column's logical type. A record
without a projection is a capability hold naming its reason.
retained-check is offline.

Eager modes own tests/fixtures/eager-query.json and eager-files: geometry
answers are pinned SQL captures, with area comparisons within 2B
(backends/cuda/contracts/geometry-functions.md, "Area"). Ingress
files are independent authored inputs.
eager-buffer.json and eager-buffer-arguments.json retain externally captured
GeoPandas/pandas presentation and argument-precedence observations, over
unchanged SDK geometry inputs; checks never rerun that reference.

eager-envelope-check verifies the sealed geometry, length and container answers in
tests/fixtures/eager-envelope.json against their authored inputs and capture SQL offline.

    uv run --group benchmark python tools/geometry_functions_file_fixture.py check

Expected rows are PostgreSQL's text output with Booleans written as the query
CLI writes them (`true`/`false`). The manifest gives each case's column kinds:
`i` an integer, `b` a Boolean, `t`, `s` and `g` text compared exactly, `f`
a float8 within 1e-12 relative and `a` within 1e-9, `d` PostgreSQL's
float8send hex compared bit for bit, `m` a raw pair metric and `k` a pair
metric / 1000 as float8send hex graded by the propagated point-pair band,
and `l` a length or perimeter as
float8send hex compared by the LENGTH tolerance of
`backends/cuda/contracts/geometry-functions.md`, and `c` a centroid:
a float8 ordinate, or a Point's EWKB with its header exact, within
CENTROID's agreement allowance of the geometry each row's centroid is of
(`centroid_batch` in the live test; any other cell of the column as text);
Buffer EWKB cells compare by the BUFFER tolerance
(`buffer_columns` in `crates/execution/tests/live/geometry_functions_live.rs`). A case
marked ordered has a total ORDER BY and is compared row for row; the others
as row multisets, sorted here. A case with an `error` expects PostgreSQL's
error instead of rows (`generate.error_case`); a case with a `refusal` expects
cuGeo's refusal where PostgreSQL answers: with its native status and reason, or
without a status as the planner's capability refusal naming its reason, which
no native call raises.

The pinned PostGIS ran outside the repository and its answers are stored. `check` reads the
fixture only: the reference identity, the sha256 of every stored file and of the capture SQL
(tools/oracle_manifest.py), the SQL and input values against the generator, and each stored
error against its case's expected code, SQLSTATE and divergence (`generate.error_case`).
"""

from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/execution/tests/fixtures/geometry-functions"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "backends/cudf/tests/fixtures/stage_oracle"))

import generate  # noqa: E402
import wkb_emptiness_file_fixture as wkb  # noqa: E402
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402
from lateral_knn_file_fixture import st_knn_lateral  # noqa: E402

SCHEMA = "geometry_functions"
NAN = float("nan")


def ring(*points):
    return list(points)


# Realistic non-dyadic coordinates (a building footprint).
FOOTPRINT = ring(
    (-71.1776585052917, 42.3902909739571),
    (-71.1776820268866, 42.3903701743239),
    (-71.1776063012595, 42.3903825660754),
    (-71.1775826583081, 42.3903033653531),
    (-71.1776585052917, 42.3902909739571),
)

# (id, WKB or None)
GEOMS = [
    (1, wkb.point((1, 2))),
    (2, wkb.point((3, 4), "z", rest=[5.0])),
    (3, wkb.point((5, 6), "m", rest=[7.0])),
    (4, wkb.point(wkb.EMPTY_POINT)),
    (5, wkb.line([(0, 0), (3, 4), (3, 8)])),
    (6, wkb.line([(2, 2), (2, 5)], little=False)),
    (7, wkb.polygon([wkb.square(0, 0, 4, 3)])),
    (8, wkb.polygon([wkb.square(0, 0, 10, 10), list(reversed(wkb.square(2, 2, 4, 4)))])),
    (9, wkb.polygon([ring((0, 0), (0, 5), (7, 1), (0, 0))])),  # clockwise
    (10, wkb.multi(4, [wkb.point((0, 0)), wkb.point((2, 0)), wkb.point((1, 3))])),
    (11, wkb.multi(5, [wkb.line([(0, 0), (1, 1)]), wkb.line([(2, 2), (4, 2)])])),
    (
        12,
        wkb.multi(
            6,
            [
                wkb.polygon([wkb.square(0, 0, 1, 1)]),
                wkb.polygon([ring((3, 3), (5, 3), (5, 6), (3, 3))]),
            ],
        ),
    ),
    (13, wkb.polygon([])),
    (14, wkb.multi(6, [])),
    (15, None),
    (16, wkb.polygon([[(x, y, 1.0) for x, y in wkb.square(0, 0, 2, 2)]], "z")),
    (17, wkb.line([(0, 0, 1.0), (0, 3, 2.0)], "m")),
    (18, wkb.polygon([FOOTPRINT])),
    (19, wkb.point((-122.4194, 37.7749), little=False)),
    (20, wkb.multi(6, [wkb.polygon([FOOTPRINT]), wkb.polygon([wkb.square(-71.2, 42.3, -71.19, 42.31)])])),
]


# A self-overlapping line on an integer grid: the geometry library 3.9's floating-point
# buffer at 0.5 throws a TopologyException and the SQL oracle answers from its
# snap-rounding retry; the engine snap-rounds that row too, on its own grid.
KNOT = wkb.line(
    [(3, 4), (0, 4), (3, 2), (1, 1), (0, 3), (3, 0), (0, 0), (1, 3), (3, 4), (2, 1), (1, 4),
     (0, 2), (0, 3), (3, 1), (4, 3), (0, 4), (1, 3), (1, 1), (2, 1), (0, 4), (4, 1), (1, 3),
     (4, 0), (4, 1), (3, 1), (0, 4), (1, 4), (4, 4), (0, 1), (3, 3), (0, 4), (0, 3)]
)

# (id, WKB or None, float8 weight): the knot's weight is 0.
KNOTS = [
    (1, wkb.point((1, 2)), 1.0),
    (2, wkb.line([(0, 0), (5, 5), (10, 0)]), 2.0),
    (3, KNOT, 0.0),
    (4, wkb.polygon([wkb.square(0, 0, 10, 10)]), 4.0),
    (5, None, None),
]


def days_from_civil(year: int, month: int, day: int) -> int:
    """Days since 1970-01-01 of a proleptic Gregorian date (astronomical year)."""
    year -= month <= 2
    era = year // 400  # floor division: no correction for negative years
    yoe = year - era * 400
    doy = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def micros(year, month, day, hour=0, minute=0, second=0, micro=0, bc=False) -> int:
    if bc:
        year = 1 - year  # PostgreSQL's 1 BC is astronomical year 0
    seconds = days_from_civil(year, month, day) * 86400 + hour * 3600 + minute * 60 + second
    return seconds * 1_000_000 + micro


# id -> timestamp (microseconds since 1970-01-01, or None)
SEEN = {
    1: micros(2024, 2, 29, 23, 59, 59, 999_999),
    2: micros(1969, 12, 31, 23, 59, 59, 500_000),
    3: micros(2021, 1, 3, 12),  # a Sunday in ISO week 53 of 2020
    4: micros(44, 3, 15, 12, bc=True),
    5: micros(2000, 1, 1),
    6: micros(1900, 3, 1, 6, 30),
    7: None,
    8: micros(2026, 10, 4, 0, 52, 1, 123_456),
    9: micros(1970, 1, 1),
    10: micros(2008, 12, 29, 8),  # ISO week 1 of 2009
    11: micros(1, 1, 1),
    12: micros(1, 12, 31, 23, 0, 0, 1, bc=True),
    13: micros(2001, 1, 1, 0, 0, 0, 1),
    14: micros(1999, 12, 31, 23, 59, 59),
    15: micros(2100, 3, 1, 1, 2, 3, 4),
    16: micros(1000, 1, 1),
    17: micros(2020, 12, 31, 18, 45),
    18: micros(1600, 2, 29, 2),
    19: micros(2024, 6, 15, 23),
    20: micros(800, 7, 4, 4, 4, 4, 40, bc=True),
}

# id -> float8 weight (None: NULL)
WEIGHT = {
    1: 0.1, 2: 0.3, 3: -0.1, 4: None, 5: 2.5, 6: 0.0, 7: NAN, 8: 1.75, 9: -3.25,
    10: 0.24, 11: 0.26, 12: 100.0, 13: None, 14: 7.0, 15: 0.5, 16: -0.5, 17: 1e-300,
    18: 12.125, 19: 3.0, 20: 0.75,
}


def _line(count: int, first: int) -> bytes:
    """A LineString of `count` points: (x, 0.5) with x the `first`-th double
    after 0.5, then (0, 0), (1, 1) and (0.25, 0.75) repeated."""
    x = 0.5
    for _ in range(first):
        x = math.nextafter(x, 1.0)
    return wkb.line([(x, 0.5), (0.0, 0.0), (1.0, 1.0)] + [(0.25, 0.75)] * (count - 3))


# (id, WKB or None): LineStrings of the box [0, 1]^2, so their keys tie on
# its hash and order by the point count's little-endian bytes (259 = 0x103
# before 4), then the first point; row 12 equals row 0; EMPTY; NULL.
# crates/execution/tests/live/geometry_order_keys_live.rs builds these
# rows, checks them against lines.parquet byte for byte and checks its model
# of their order against the Sort case's.
LINE_COUNTS = (3, 4, 259, 260, 3, 4, 259, 260, 3, 260, 4, 259, 3)
LINES = [
    *((i, _line(count, (i * 7) % 13 if i < 12 else 0)) for i, count in enumerate(LINE_COUNTS)),
    (13, wkb.line([])),
    (14, None),
]

def _scattered(count: int, seed: int) -> list[tuple[float, float]]:
    """`count` scattered non-dyadic vertices."""
    return [
        ((i * 1000 + (i * seed % 7) * 130 - 33000) / 10000,
         (((i * i + seed) % 97) * 2900 - 111000) / 10000)
        for i in range(count)
    ]


# (id, Point a, Point b, path WKB or None): ST_Length(ST_MakeLine(a, b))
# beside ST_Length(path) in one Project, the path of every family.
TRACKS = [
    (1, (0.0, 0.0), (3.0, 4.0), wkb.line(FOOTPRINT)),
    (2, (1.0, 1.0), (1.0, 1.0),
     wkb.multi(5, [wkb.line(_scattered(70, 3)), wkb.line([(0, 0), (0.1, 0.2)])])),
    (3, FOOTPRINT[0], FOOTPRINT[2], wkb.line(_scattered(100, 11))),
    (4, (2.0, 0.0), (5.0, 0.0), wkb.polygon([FOOTPRINT])),
    (5, (0.0, 1.0), (0.0, 2.0), wkb.point((1, 1))),
    (6, (0.5, 0.5), (0.25, 0.75), wkb.line([])),
    (7, (3.0, 3.0), (4.0, 4.0), None),
    (9, (0.0, 0.0), (2.0, 0.0),
     wkb.multi(5, [wkb.line([]), wkb.line([(0, 0), (3, 4)]), wkb.line([(1, 1), (1, 2)])])),
]

EDGES = [
    (1, wkb.line([])),
    (2, wkb.multi(4, [])),
    (3, wkb.multi(5, [])),
    (4, wkb.multi(4, [wkb.point((1e308, 0)), wkb.point((1e308, 1))])),
    (5, None),
]

# (id, WKB or None): Polygons over the join_point rows (2i - 1, 2i): the first
# holds point 1, the second points 2 to 4, the last none; NULL and EMPTY.
COVERS = [
    (1, wkb.polygon([wkb.square(0.0, 1.0, 2.0, 3.0)])),
    (2, wkb.polygon([wkb.square(2.0, 3.0, 8.0, 9.0)])),
    (3, None),
    (4, wkb.polygon([])),
    (5, wkb.polygon([wkb.square(20.0, 20.0, 21.0, 21.0)])),
]

# The SQL squared-length formula overflows near 1.34e154 even when the exact
# segment length is finite; these rows use the independent LENGTH model.

def _walk(count: int, x: float, y: float, step: float, seed: int) -> list[tuple[float, float]]:
    """`count` vertices from (x, y), each step at most `step` in X and Y."""
    out, state = [], seed
    for _ in range(count):
        out.append((x, y))
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        x += step * ((state >> 11) / 2**53 - 0.3)
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        y += step * ((state >> 11) / 2**53 - 0.5)
    return out


PATHS = [
    (1, wkb.line(_walk(10000, 0.1, 0.2, 1.7, 1))),
    (2, wkb.multi(5, [wkb.line([]), wkb.line(_walk(40, 3.0, 1.0, 0.9, 2)), wkb.line([]),
                      wkb.line(_walk(3, -2.0, 7.5, 0.7, 3)), wkb.line([])])),
    (3, wkb.multi(5, [wkb.line([]) if i % 7 == 3 else wkb.line(_walk(2 + i % 4, i, 0.5, 0.9, i))
                      for i in range(400)])),
    (4, wkb.line(_walk(2000, 512345.678, 5123456.789, 10.0, 4))),
    (5, wkb.line(_walk(40, 499999.9, 4999999.9, 0.1, 5))),
    (6, wkb.line(_walk(3000, -122.4194, 37.7749, 1e-4, 6))),
    (7, wkb.line([(1.5, 2.25), (1.5, 2.25), (4.1, 2.25), (4.1, 2.25), (4.1, 7.3)])),
    (8, wkb.line([(0, 0), (2, 0), (0, 0)])),
    (9, wkb.line([(5, 5), (5, 5), (5, 5)])),
    (10, wkb.multi(5, [wkb.line([(0, 0), (3, 4), (3, 16)]), wkb.line([(1, 1), (1, 6)])])),
    (11, wkb.line(_walk(33, 0.3, 0.7, 0.5, 11))),
    *((12 + k, wkb.line([(0, 0), (10.0 ** (150 + 25 * k), 0)])) for k in range(7)),
    (19, wkb.line([(-1e300, -1e300), (1e300, 1e300)])),
    (20, wkb.multi(5, [wkb.line([(0, 0), (1e308, 0)]), wkb.line([(0, 0), (1e308, 0)])])),
    (21, wkb.line([(0, 0), (1e-200, 0)])),
    (22, wkb.polygon([wkb.square(0, 0, 4, 3)])),
    (23, wkb.line([])),
    (24, None),
]
PATH_LENGTH = "ST_Length(ST_GeomFromWKB(geom))"

# (id, Point a, Point b, float8 w) of `legs`: None is NULL, EMPTY_POINT is
# POINT EMPTY. Fields of a relation of at most one row (a LIMIT 1 or LIMIT 0
# over it, a zero-or-one side joined to another) are per-row operands of the
# point metrics, distances and predicates over them, as any row is.
LEGS = [
    (1, (0.0, 0.0), (3.0, 4.0), 0.5),
    (2, (1.0, 1.0), None, 1.0),
    (3, wkb.EMPTY_POINT, (2.0, 2.0), 2.0),
    (4, (5.0, 5.0), (5.0, 5.0), None),
    (5, (2.0, 0.0), (2.0, 3.0), 0.25),
    (6, None, None, 1.0),
]

# (id, WKB or None) of `collections`: GeometryCollection rows beside the
# rows of other families. GeometryType reads every row; a measure reads a
# collection row only where a filter, CASE arm or AND keeps it on that row,
# and is refused there.
COLLECTIONS = [
    (1, wkb.polygon([wkb.square(0.0, 0.0, 2.0, 2.0)])),
    (2, wkb.multi(7, [wkb.point((1.0, 2.0)), wkb.polygon([wkb.square(0.0, 0.0, 1.0, 1.0)])])),
    (3, None),
    (4, wkb.point((3.0, 4.0))),
    (5, wkb.multi(7, [wkb.multi(7, [wkb.line([(0.0, 0.0), (1.0, 1.0)])])])),
    (6, wkb.multi(7, [])),
    (7, wkb.multi(6, [wkb.polygon([wkb.square(0.0, 0.0, 1.0, 3.0)])])),
]
COLLECTION_ROWS = {2, 5, 6}

JOIN_INPUTS = {}
for family in ("point", "polygon"):
    for nullable in (False, True):
        name = f"join_{family}_{'nullable' if nullable else 'required'}"
        rows = []
        for i in range(1, 5):
            geometry = (
                wkb.point((2.0 * i - 1.0, 2.0 * i))
                if family == "point"
                else wkb.polygon([wkb.square(3.0 * i, 0.0, 3.0 * i + 1.0, 1.0)])
            )
            rows.append((i, f"payload-{i}", None if nullable and i == 3 else geometry))
        JOIN_INPUTS[name] = (nullable, rows)

G = "ST_GeomFromWKB(geom)"
C = f"ST_Centroid({G})"
V = f"ST_Envelope({G})"
H = f"ST_ConvexHull({G})"
POINT_HULL = "ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(a))))"
UNIT_TRIANGLE = "ST_GeomFromText('POLYGON ((0 0, 1 0, 0 1, 0 0))')"
HALF_SQUARE = "ST_GeomFromText('POLYGON ((0 0, 2 0, 0 2, 0 0))')"
# ST_Length of operands whose type holds no LineString (derived Points and
# Polygons, constructors and literals; NULL for a NULL row): name -> operand.
NONLINEAR_OPERANDS = {
    "c": C,
    "b": f"ST_Buffer({G}, 1.0)",
    "p": "ST_MakePoint(1.0, 2.0)",
    "t": "ST_GeomFromText('POINT (1 2)')",
    "q": "ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))')",
}
NONLINEAR_LENGTHS = ", ".join(
    f"ST_Length({operand}) AS {name}" for name, operand in NONLINEAR_OPERANDS.items())

# cuGeo's TypeMismatch has no SQLSTATE and words the error differently.
CANNOT_MATCH = generate.divergence(
    "cuGeo's message lacks PostgreSQL's types", wording=True,
    cugeo_message="the values have no common type")

# The SQL oracle's XX000 errors for a value it rejects on an evaluated row: a
# non-finite ST_Buffer distance on a row that is neither NULL nor EMPTY, and
# a negative ST_DWithin radius on a row that is not NULL (EMPTY included).
NON_FINITE_DISTANCE = ("distance must be a finite value", "CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE", "XX000")
INVALID_BUFFER_STYLE = (
    "Invalid buffer parameter: unknown", "CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE", "XX000",
    generate.divergence(
        "the native Buffer body reports the invalid-style class without echoing the parameter",
        wording=True, cugeo_message="invalid buffer style",
    ),
)
NEGATIVE_RADIUS = ("Tolerance cannot be less than zero", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", "XX000")

MIXED_SRID = ("Operation on mixed SRID geometries", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", "XX000")
LABELED_SQUARE = "POLYGON((0 0, 5 0, 5 5, 0 5, 0 0))"
LABELED_SQUARE_4326 = f"ST_SetSRID(ST_GeomFromText('{LABELED_SQUARE}'), 4326)"
LABELED_ORIGIN_3857 = "ST_SetSRID(ST_GeomFromText('POINT(0 0)'), 3857)"

# ST_X of an ST_Buffer result: the buffer's type admits no Point, so the
# planner refuses the Point accessor as a missing capability before any native
# call, where PostgreSQL answers its NULL rows.
NARROWED_POINT_OPERAND = ("needs a Point operand", None)

# name -> (sql, column kinds, whether its ORDER BY is total, the error both
#          PostgreSQL and the engine raise as (the part of PostgreSQL's message
#          that identifies it, cuGeo's failure code, cuGeo's SQLSTATE; see
#          generate.error_case), the refusal the engine
#          reports where PostgreSQL answers, a capability not implemented yet,
#          as (its reason, its native status name), (its reason, None) for the
#          planner's, or PLANNER_REFUSAL; an optional final item, 'none',
#          states that the stored rows are empty, which are otherwise at least one)
CASES = {
    "logical-geometry": (
        f"SELECT id, id AS repeated, w, {G} AS geom, ST_Area({G}) AS area FROM flat",
        "iifgf", False, None, None,
    ),
    "logical-unread": (
        f"SELECT id, id AS repeated, w FROM (SELECT id, w, {G} AS geom FROM flat) q",
        "iif", False, None, None,
    ),
    "measures": (
        f"SELECT id, ST_NPoints({G}) AS n, ST_GeometryType({G}) AS st,"
        f" ST_XMin({G}) AS x0, ST_YMin({G}) AS y0, ST_XMax({G}) AS x1, ST_YMax({G}) AS y1,"
        f" ST_Area({G}) AS a FROM shapes ORDER BY id",
        "iitfffff", True, None, None,
    ),
    "lengths": (
        f"SELECT id, ST_Length({G}) AS l, ST_Length({G}) / 1000 AS km FROM shapes ORDER BY id",
        "ill", True, None, None,
    ),
    "lengths-sorted": (
        f"SELECT id, ST_Length({G}) / 1000 AS km FROM shapes WHERE ST_Length({G}) >= 0"
        " ORDER BY km DESC, id",
        "il", True, None, None,
    ),
    "lengths-beside-pair-metric": (
        "SELECT id, ST_Length(ST_MakeLine(ST_GeomFromWKB(a), ST_GeomFromWKB(b))) AS d,"
        " ST_Length(ST_GeomFromWKB(path)) AS l FROM tracks",
        "iml", False, None, None,
    ),
    "path-lengths": (
        f"SELECT id, {PATH_LENGTH} AS l, {PATH_LENGTH} / 1000 AS km FROM paths ORDER BY id",
        "ill", True, None, None,
    ),
    "lengths-of-nonlinear-operands": (
        f"SELECT id, {NONLINEAR_LENGTHS} FROM flat ORDER BY id",
        "iddddd", True, None, None,
    ),
    "geometry-type-names": (
        f"SELECT id, GeometryType({G}) AS t, ST_GeometryType({G}) AS st FROM plain ORDER BY id",
        "itt", True, None, None,
    ),
    "collection-type-names": (
        f"SELECT id, GeometryType({G}) AS t, ST_GeometryType({G}) AS st FROM collections ORDER BY id",
        "itt", True, None, None,
    ),
    "collection-areas-filtered": (
        f"SELECT id, ST_Area({G}) AS a FROM collections"
        f" WHERE id NOT IN ({', '.join(str(i) for i in sorted(COLLECTION_ROWS))}) ORDER BY id",
        "if", True, None, None,
    ),
    "collection-measures-behind-case": (
        "SELECT id"
        + "".join(
            f", CASE WHEN id IN ({', '.join(str(i) for i in sorted(COLLECTION_ROWS))}) THEN {other}"
            f" ELSE {measure} END AS {name}"
            for name, measure, other in (
                ("a", f"ST_Area({G})", "-1.0"),
                ("l", f"ST_Length({G})", "-1.0"),
                ("n", f"ST_NPoints({G})", "-1"),
                ("x", f"ST_XMin({G})", "-1.0"),
                ("c", f"ST_X(ST_Centroid({G}))", "-1.0"),
                ("e", f"ST_YMax(ST_Envelope({G}))", "-1.0"),
            )
        )
        + " FROM collections ORDER BY id",
        "iffifcf", True, None, None,
    ),
    "collection-areas-behind-and": (
        f"SELECT id FROM collections WHERE id NOT IN"
        f" ({', '.join(str(i) for i in sorted(COLLECTION_ROWS))}) AND ST_Area({G}) > 0.5 ORDER BY id",
        "i", True, None, None,
    ),
    "collection-areas": (
        f"SELECT id, ST_Area({G}) AS a FROM collections",
        "if", False, None,
        ("unsupported geometry family GeometryCollection", "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH"),
    ),
    "geometry-type-of-m": (
        f"SELECT id, GeometryType({G}) AS t FROM shapes",
        "it", False, None,
        ("GeometryType of an XYM record is not computed", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "centroids": (
        f"SELECT id, ST_X({C}) AS x, ST_Y({C}) AS y, ST_IsEmpty({C}) AS e FROM shapes ORDER BY id",
        "iccb", True, None, None,
    ),
    "guarded-centroids": (
        f"SELECT id, ST_X(CASE WHEN w > 0 THEN {C} ELSE NULL::geometry END) AS x,"
        f" ST_Y(CASE WHEN w > 0 THEN {C} ELSE NULL::geometry END) AS y,"
        f" ST_IsEmpty(CASE WHEN w > 0 THEN {C} ELSE NULL::geometry END) AS e FROM shapes ORDER BY id",
        "iccb", True, None, None,
    ),
    "guarded-centroids-without-else": (
        f"SELECT id, ST_IsEmpty(CASE WHEN w > 0 THEN {C} END) AS e FROM shapes ORDER BY id",
        "ib", True, None, None,
    ),
    "guarded-geometry-of-two-calls": (
        f"SELECT id, ST_GeometryType(CASE WHEN w > 0 THEN {C} ELSE {V} END) AS t,"
        f" ST_NPoints(COALESCE({C}, {V})) AS n FROM shapes ORDER BY id",
        "iti", True, None, None,
    ),
    "geometry-case-of-null-arms": (
        "SELECT id, ST_IsEmpty(CASE WHEN w > 0 THEN NULL::geometry ELSE NULL END) AS e"
        " FROM shapes ORDER BY id",
        "ib", True, None, None,
    ),
    "geometry-case-centroid-or-original": (
        f"SELECT id, CASE WHEN w > 0 THEN {C} ELSE {G} END AS g FROM flat ORDER BY id",
        "ic", True, None, None,
    ),
    "geometry-case-original-or-centroid": (
        f"SELECT id, CASE WHEN w > 0 THEN {G} ELSE {C} END AS g FROM flat ORDER BY id",
        "ic", True, None, None,
    ),
    "geometry-case-without-else": (
        f"SELECT id, w, CASE WHEN w > 1 THEN {G} END AS g FROM flat",
        "ifs", False, None, None,
    ),
    "geometry-case-of-two-calls": (
        f"SELECT id, CASE WHEN w > 0.5 THEN {V} ELSE {C} END AS g FROM flat ORDER BY id",
        "ic", True, None, None,
    ),
    "geometry-case-nested-with-constant": (
        f"SELECT id, CASE WHEN w > 1 THEN CASE WHEN id > 10 THEN {C}"
        f" ELSE ST_GeomFromText('POINT (1 2)') END WHEN w IS NULL THEN NULL ELSE {V} END AS g"
        " FROM flat ORDER BY id",
        "ic", True, None, None,
    ),
    "geometry-case-all-null": (
        f"SELECT id, CASE WHEN w > 0 THEN NULL::geometry END AS a,"
        f" CASE WHEN id > 100 THEN {C} ELSE NULL END AS b FROM flat ORDER BY id",
        "iss", True, None, None,
    ),
    "geometry-case-zero-rows": (
        f"SELECT id, CASE WHEN w > 0 THEN {C} ELSE {G} END AS g FROM flat WHERE id > 100",
        "is", False, None, None, "none",
    ),
    "geometry-case-filtered-top-k": (
        f"SELECT id, CASE WHEN w > 0.2 THEN {V} ELSE {C} END AS g FROM flat"
        " WHERE id <> 5 ORDER BY id DESC LIMIT 7",
        "ic", True, None, None,
    ),
    "geometry-case-sort-key": (
        f"SELECT id, CASE WHEN w > 1 THEN {G} ELSE {C} END AS g FROM flat ORDER BY g, id",
        "ic", True, None, None,
    ),
    "geometry-case-consumers": (
        f"SELECT id, ST_NPoints(CASE WHEN w > 1 THEN {G} ELSE {C} END) AS n,"
        f" ST_DWithin(CASE WHEN w > 1 THEN {G} ELSE {C} END, ST_GeomFromText('POINT (0 0)'), 3)"
        f" AS d FROM flat WHERE ST_IsEmpty(CASE WHEN w > 1 THEN {G} ELSE {C} END) IS NOT TRUE",
        "iib", False, None, None,
    ),
    "geometry-case-point-lead-consumers": (
        f"SELECT id, ST_NPoints(CASE WHEN w > 1 THEN {C} ELSE {G} END) AS n,"
        f" ST_DWithin(CASE WHEN w > 1 THEN {C} ELSE {G} END, ST_GeomFromText('POINT (0 0)'), 3) AS d,"
        f" ST_Distance(CASE WHEN w > 1 THEN {C} ELSE {G} END, ST_GeomFromText('POINT (1 1)')) AS m"
        f" FROM flat ORDER BY CASE WHEN w > 1 THEN {C} ELSE {G} END, id",
        "iibf", True, None, None,
    ),
    "geometry-case-point-lead-topology": (
        f"SELECT id, ST_Intersects(CASE WHEN w > 1 THEN {C} ELSE {G} END,"
        " ST_GeomFromText('POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0))')) AS i FROM knots ORDER BY id",
        "ib", True, None, None,
    ),
    "geometry-case-scalar-subquery-null": (
        f"SELECT id, (SELECT CASE WHEN id > 0 THEN {G} ELSE NULL END FROM flat WHERE id = 15) AS g"
        " FROM flat ORDER BY id",
        "is", True, None, None,
    ),
    "geometry-case-excluded-raise": (
        f"SELECT id, CASE WHEN ST_IsEmpty({G}) THEN ST_Buffer({G}, 'NaN'::float8) ELSE {C} END"
        " AS g FROM flat ORDER BY id",
        "ic", True, None, None,
    ),
    "geometry-case-selected-raise": (
        f"SELECT id, CASE WHEN id = 6 THEN ST_Buffer({G}, 'NaN'::float8) ELSE {G} END AS g"
        " FROM flat",
        "is", False, NON_FINITE_DISTANCE, None,
    ),
    "geometry-case-beside-integer": (
        f"SELECT id, CASE WHEN w > 0 THEN {C} ELSE 1 END AS c FROM shapes",
        "it", False,
        ("cannot be matched", "TypeMismatch", None, CANNOT_MATCH), None,
    ),
    "envelopes": (
        f"SELECT id, ST_GeometryType({V}) AS t, ST_NPoints({V}) AS n, ST_Area({V}) AS a,"
        f" ST_XMin({V}) AS x0, ST_YMax({V}) AS y1, ST_X(ST_Centroid({V})) AS cx FROM shapes",
        "itifffc", False, None, None,
    ),
    "convex-hulls": (
        f"SELECT id, {H} AS g FROM flat ORDER BY id",
        "is", True, None, None,
    ),
    "convex-hull-measures": (
        f"SELECT id, ST_GeometryType({H}) AS t, ST_NPoints({H}) AS n, ST_Area({H}) AS a,"
        f" ST_XMin({H}) AS x0, ST_YMax({H}) AS y1, ST_IsEmpty({H}) AS e FROM shapes",
        "itifffb", False, None, None,
    ),
    "convex-hull-solidity": (
        f"SELECT id, ST_Area({G}) / ST_Area({H}) AS solidity FROM flat"
        f" WHERE ST_Intersects({H}, ST_GeomFromText('POINT (1 1)'))"
        f" AND ST_Area({H}) > 0 ORDER BY solidity, id",
        "if", True, None, None,
    ),
    "convex-hull-with-z-or-m": (
        f"SELECT id, {H} AS g FROM shapes",
        "is", False, None, ("would keep the Z or M ordinates", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "convex-hull-beside-point-hull": (
        f"SELECT {POINT_HULL} AS h, ST_NPoints(ST_ConvexHull({UNIT_TRIANGLE})) AS n,"
        f" ST_Area(ST_ConvexHull({HALF_SQUARE})) AS s FROM tracks",
        "fif", False, None, None,
    ),
    "convex-hull-keyed-point-hull": (
        f"SELECT ST_NPoints(ST_ConvexHull(ST_GeomFromWKB(path))) AS k, {POINT_HULL} AS h"
        " FROM tracks GROUP BY 1",
        "if", False, None, None,
    ),
    "convex-hull-having-beside-point-hull": (
        f"SELECT id % 2 AS k, {POINT_HULL} AS h FROM tracks GROUP BY 1"
        f" HAVING {POINT_HULL} >= 0 AND ST_Area(ST_ConvexHull({HALF_SQUARE})) > 1",
        "if", False, None, None,
    ),
    "fill-ratio": (
        f"SELECT id, ST_Area({G}) / ST_Area({V}) AS fill FROM shapes"
        f" WHERE ST_Area({V}) > 0 ORDER BY fill DESC, id",
        "if", True, None, None,
    ),
    "type-groups": (
        f"SELECT ST_GeometryType({G}) AS t, count(*) AS c, sum(ST_NPoints({G})) AS n,"
        f" max(ST_XMax({G})) AS x FROM shapes GROUP BY 1",
        "tiif", False, None, None,
    ),
    "filtered-by-measure": (
        f"SELECT id FROM shapes WHERE ST_NPoints({G}) >= 4 AND ST_XMin({G}) >= 0",
        "i", False, None, None,
    ),
    "largest-areas": (
        f"SELECT id, ST_Area({G}) AS a, ST_Y({C}) AS cy FROM shapes"
        f" ORDER BY a DESC NULLS LAST, id LIMIT 6",
        "ifc", True, None, None,
    ),
    "point-buffers": (
        f"SELECT id, ST_Area(ST_Buffer({G}, 0.5)) AS a, ST_NPoints(ST_Buffer({G}, 0.5)) AS n,"
        f" ST_XMax(ST_Buffer({G}, 0.5)) AS x1, ST_IsEmpty(ST_Buffer({G}, -1.0)) AS gone"
        f" FROM shapes WHERE ST_GeometryType({G}) = 'ST_Point' ORDER BY id",
        "iaiab", True, None, None,
    ),
    "buffers-of-every-family": (
        f"SELECT id, ST_Area(ST_Buffer({G}, 0.5)) AS a, ST_NPoints(ST_Buffer({G}, 0.5)) AS n,"
        f" ST_Area(ST_Buffer({G}, -0.25)) AS eroded FROM shapes",
        "iaia", False, None, None,
    ),
    "buffers-quad-segs-4": (
        f"SELECT id, ST_Buffer({G}, 0.5, 'quad_segs=4') AS grown,"
        f" ST_Buffer({G}, -0.25, 'quad_segs=4') AS eroded FROM shapes",
        "itt", False, None, None,
    ),
    "buffers-quad-segs-16": (
        f"SELECT id, ST_Buffer({G}, 0.5, 'quad_segs=16') AS grown,"
        f" ST_Buffer({G}, -0.25, 'quad_segs=16') AS eroded FROM shapes",
        "itt", False, None, None,
    ),
    "buffer-integer-resolutions": (
        f"SELECT id, ST_NPoints(ST_Buffer({G}, 0.5, 4)) AS n4, ST_Area(ST_Buffer({G}, 0.5, 4)) AS a4,"
        f" ST_NPoints(ST_Buffer({G}, 0.5, 8)) AS n8, ST_Area(ST_Buffer({G}, 0.5, 8)) AS a8,"
        f" ST_NPoints(ST_Buffer({G}, 0.5, 16)) AS n16, ST_Area(ST_Buffer({G}, 0.5, 16)) AS a16"
        f" FROM shapes ORDER BY id",
        "iiaiaia", True, None, None,
    ),
    "buffer-null-options": (
        f"SELECT id, ST_Buffer({G}, 0.5, NULL::integer) AS ni,"
        f" ST_Buffer({G}, 0.5, NULL::text) AS nt,"
        f" ST_Buffer({G}, NULL::float8, 'unknown=8') AS nd FROM shapes ORDER BY id",
        "ittt", True, None, None,
    ),
    "buffer-numeric-prefixes": (
        f"SELECT id, ST_NPoints(ST_Buffer({G}, 0.5, 'quad_segs=4294967304')) AS n8,"
        f" ST_Area(ST_Buffer({G}, 0.5, 'quad_segs=4294967304')) AS a8,"
        f" ST_NPoints(ST_Buffer({G}, 0.5, E'quad_segs=\\0134')) AS n4,"
        f" ST_Area(ST_Buffer({G}, 0.5, E'quad_segs=\\0134')) AS a4 FROM shapes ORDER BY id",
        "iiaia", True, None, None,
    ),
    "buffer-invalid-style-nonempty": (
        f"SELECT id, ST_Buffer({G}, 0.5, 'unknown=8') AS g FROM shapes",
        "it", False, INVALID_BUFFER_STYLE, None,
    ),
    "buffer-invalid-style-before-nan": (
        f"SELECT id, ST_Buffer({G}, 'NaN'::float8, 'unknown=8') AS g FROM shapes",
        "it", False, INVALID_BUFFER_STYLE, None,
    ),
    "buffer-invalid-style-empty-and-null": (
        f"SELECT id, ST_Buffer({G}, 'NaN'::float8, 'unknown=8') AS g,"
        f" ST_IsEmpty(ST_Buffer({G}, 0.5, 'unknown=8')) AS e FROM shapes"
        f" WHERE ST_NPoints({G}) = 0 OR id = 15 ORDER BY id",
        "itb", True, None, None,
    ),
    "buffer-invalid-style-filtered-out": (
        f"SELECT id, ST_Buffer({G}, 0.5, 'unknown=8') AS g FROM shapes WHERE id < 0",
        "it", False, None, None, "none",
    ),
    "buffer-invalid-style-inactive-point": (
        f"SELECT id, id = 1 OR ST_IsEmpty(ST_Buffer({G}, 0.5, 'unknown=8')) AS e"
        f" FROM flat WHERE id = 1 OR ST_NPoints({G}) = 0 OR id = 15 ORDER BY id",
        "ib", True, None, None,
    ),
    "buffer-invalid-style-active-point": (
        f"SELECT id, id = 0 OR ST_IsEmpty(ST_Buffer({G}, 0.5, 'unknown=8')) AS e"
        f" FROM flat WHERE id = 1 OR ST_NPoints({G}) = 0 OR id = 15 ORDER BY id",
        "ib", True, INVALID_BUFFER_STYLE, None,
    ),
    "buffer-guarded-by-case": (
        "SELECT id, CASE WHEN w > 0 THEN ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) END AS a FROM knots ORDER BY id",
        "ia", True, None, None,
    ),
    "buffer-guarded-by-and": (
        "SELECT id FROM knots WHERE w > 0 AND ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) > 1",
        "i", False, None, None,
    ),
    "buffer-guarded-by-or": (
        "SELECT id FROM knots WHERE w = 0 OR ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) > 1",
        "i", False, None, None,
    ),
    "buffer-snap-rounded": (
        "SELECT id, ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) AS a FROM knots",
        "ia", False, None, None,
    ),
    "buffer-nan-distance": (
        f"SELECT id, ST_Area(ST_Buffer({G}, 'NaN'::float8)) AS a FROM flat",
        "ia", False, NON_FINITE_DISTANCE, None,
    ),
    "buffer-infinite-distance": (
        f"SELECT id, ST_Area(ST_Buffer({G}, 'Infinity'::float8)) AS a FROM flat",
        "ia", False, NON_FINITE_DISTANCE, None,
    ),
    "buffer-negative-infinite-distance": (
        f"SELECT id, ST_Area(ST_Buffer({G}, '-Infinity'::float8)) AS a FROM flat",
        "ia", False, NON_FINITE_DISTANCE, None,
    ),
    "buffer-non-finite-distance-of-one-point": (
        f"SELECT id, ST_NPoints(ST_Buffer({G}, 'NaN'::float8)) AS n FROM flat WHERE id = 1",
        "ii", False, NON_FINITE_DISTANCE, None,
    ),
    "buffer-non-finite-distances-of-empty-and-null-rows": (
        f"SELECT id, ST_IsEmpty(ST_Buffer({G}, 'NaN'::float8)) AS e,"
        f" ST_GeometryType(ST_Buffer({G}, 'Infinity'::float8)) AS t,"
        f" ST_NPoints(ST_Buffer({G}, '-Infinity'::float8)) AS n"
        f" FROM shapes WHERE ST_NPoints({G}) = 0 OR id = 15 ORDER BY id",
        "ibti", True, None, None,
    ),
    "buffer-non-finite-distance-guarded-by-case": (
        f"SELECT id, CASE WHEN ST_IsEmpty({G}) THEN ST_NPoints(ST_Buffer({G}, 'NaN'::float8)) END AS n"
        f" FROM flat ORDER BY id",
        "ii", True, None, None,
    ),
    "buffer-non-finite-distance-of-an-empty-scalar-subquery": (
        "SELECT id, ST_NPoints(ST_Buffer((SELECT ST_GeomFromWKB(geom) FROM flat WHERE id = 4),"
        " 'NaN'::float8)) AS n FROM knots ORDER BY id",
        "ii", True, None, None,
    ),
    "buffer-non-finite-distance-of-a-literal": (
        "SELECT id, ST_NPoints(ST_Buffer(ST_GeomFromText('POINT (1 2)'), 'NaN'::float8)) AS n FROM knots",
        "ii", False, NON_FINITE_DISTANCE, None,
    ),
    "derivations-of-literals": (
        "SELECT id, ST_Area(ST_Buffer(ST_GeomFromText('POINT (1 2)'), 0.5)) AS a,"
        " ST_X(ST_Centroid(ST_GeomFromText('POLYGON ((0 0, 4 0, 4 2, 0 0))'))) AS x,"
        " ST_XMax(ST_Envelope(ST_GeomFromText('POLYGON ((0 0, 3 0, 3 1, 0 0))'))) AS x1"
        " FROM knots ORDER BY id",
        "iacf", True, None, None,
    ),
    "buffer-non-finite-distance-below-top-k": (
        f"SELECT id, ST_NPoints(ST_Buffer({G}, 'NaN'::float8)) AS n FROM flat WHERE id >= 4"
        f" ORDER BY id LIMIT 1",
        "ii", True, None, None,
    ),
    "buffer-non-finite-distance-below-limit": (
        f"SELECT ST_NPoints(ST_Buffer({G}, 'Infinity'::float8)) AS n FROM flat WHERE id >= 4 LIMIT 1",
        "i", False, None, None,
    ),
    "point-accessor-of-a-buffer-of-null-rows": (
        f"SELECT id, ST_X(ST_Buffer({G}, 1.0)) AS x FROM plain WHERE id = 15",
        "if", False, None, NARROWED_POINT_OPERAND,
    ),
    "dwithin-negative-radius": (
        f"SELECT id, ST_DWithin({G}, ST_GeomFromText('POINT (2 1)'), -1.0) AS w FROM plain",
        "ib", False, NEGATIVE_RADIUS, None,
    ),
    "dwithin-negative-radius-of-empty-rows": (
        f"SELECT id, ST_DWithin(ST_GeomFromText('POINT (2 1)'), {G}, -0.5) AS w FROM plain"
        f" WHERE ST_NPoints({G}) = 0",
        "ib", False, NEGATIVE_RADIUS, None,
    ),
    "dwithin-negative-radius-of-null-rows": (
        f"SELECT id, ST_DWithin({G}, ST_GeomFromText('POINT (2 1)'), -1.0) AS w FROM plain"
        f" WHERE id = 15",
        "ib", False, None, None,
    ),
    "dwithin-negative-radius-in-a-case-arm": (
        f"SELECT id, CASE WHEN id > 100 THEN ST_DWithin({G}, ST_GeomFromText('POINT (2 1)'), -1.0) END"
        f" AS w FROM plain ORDER BY id",
        "ib", True, None, None,
    ),
    "dwithin-negative-radius-after-a-guard": (
        f"SELECT count(*) AS c FROM plain"
        f" WHERE id = 15 AND ST_DWithin({G}, ST_GeomFromText('POINT (2 1)'), -1.0)",
        "i", False, None, None,
    ),
    "dwithin-negative-zero-radius": (
        f"SELECT id, ST_DWithin({G}, ST_GeomFromText('POINT (2 1)'), '-0'::float8) AS w"
        f" FROM plain ORDER BY id",
        "ib", True, None, None,
    ),
    "pair-dwithin-negative-radius": (
        "SELECT a.id AS a, b.id AS b,"
        " ST_DWithin(ST_GeomFromWKB(b.geom), ST_GeomFromWKB(a.geom), -2.0) AS w"
        " FROM plain a JOIN knots b ON a.id % 5 = b.id",
        "iib", False, NEGATIVE_RADIUS, None,
    ),
    "extract-numeric": (
        "SELECT id, EXTRACT(YEAR FROM seen) AS y, EXTRACT(MONTH FROM seen) AS mo,"
        " EXTRACT(DAY FROM seen) AS d, EXTRACT(HOUR FROM seen) AS h,"
        " EXTRACT(MINUTE FROM seen) AS mi, EXTRACT(SECOND FROM seen) AS s,"
        " EXTRACT(MILLISECOND FROM seen) AS ms, EXTRACT(MICROSECOND FROM seen) AS us,"
        " EXTRACT(EPOCH FROM seen) AS ep, EXTRACT(DOW FROM seen) AS dow,"
        " EXTRACT(ISODOW FROM seen) AS idow, EXTRACT(DOY FROM seen) AS doy,"
        " EXTRACT(WEEK FROM seen) AS wk, EXTRACT(ISOYEAR FROM seen) AS iy,"
        " EXTRACT(QUARTER FROM seen) AS q, EXTRACT(DECADE FROM seen) AS dec,"
        " EXTRACT(CENTURY FROM seen) AS cen, EXTRACT(MILLENNIUM FROM seen) AS mil"
        " FROM shapes ORDER BY id",
        "t" * 19, True, None, None,
    ),
    "date-part-float": (
        "SELECT id, date_part('year', seen) AS y, date_part('second', seen) AS s,"
        " date_part('milliseconds', seen) AS ms, date_part('epoch', seen) AS ep,"
        " date_part('week', seen) AS wk, date_part('isoyear', seen) AS iy,"
        " date_part('century', seen) AS cen FROM shapes ORDER BY id",
        "ifffffff", True, None, None,
    ),
    "extract-date": (
        "SELECT id, EXTRACT(YEAR FROM day) AS y, EXTRACT(EPOCH FROM day) AS ep,"
        " EXTRACT(DOW FROM day) AS dow, EXTRACT(WEEK FROM day) AS wk,"
        " EXTRACT(ISOYEAR FROM day) AS iy, EXTRACT(CENTURY FROM day) AS cen,"
        " date_part('epoch', day) AS dep, date_part('hour', day) AS dh FROM shapes ORDER BY id",
        "i" + "t" * 6 + "ff", True, None, None,
    ),
    "extract-julian": (
        "SELECT id, EXTRACT(JULIAN FROM seen) AS j, EXTRACT(j FROM seen) AS jj,"
        " date_part('julian', seen) AS dj, date_part('JD', seen) AS djd"
        " FROM shapes ORDER BY id",
        "itttt", True, None, None,
    ),
    "extract-julian-date": (
        "SELECT id, EXTRACT(JULIAN FROM day) AS j, date_part('julian', day) AS dj"
        " FROM shapes ORDER BY id",
        "itt", True, None, None,
    ),
    "extract-julian-scales": (
        "SELECT EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00') AS s0,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.000001') AS s1,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.000864') AS s864,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.000865') AS s865,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.009999') AS s9999,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.01') AS s10k,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.864') AS s864k,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:00.8641') AS s8641,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:00:08.65') AS s8650k,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 00:01:40') AS s100,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 12:00:00') AS noon,"
        " EXTRACT(julian FROM TIMESTAMP '2000-01-01 23:59:59.999999') AS last,"
        " EXTRACT(julian FROM TIMESTAMP '4714-11-24 00:00:00 BC') AS first,"
        " EXTRACT(julian FROM TIMESTAMP '4714-11-24 00:00:00.000001 BC') AS first1,"
        " EXTRACT(julian FROM TIMESTAMP '294247-01-10 04:00:54.775807') AS final,"
        " date_part('julian', TIMESTAMP '2000-01-01 13:37:21.123456') AS dpart"
        " FROM shapes WHERE id = 1",
        "t" * 16, False, None, None,
    ),
    "extract-date-time-field": (
        "SELECT id, EXTRACT(HOUR FROM day) AS h FROM shapes",
        "it", False, ('unit "hour" not supported for type date', "Unsupported", "0A000"), None,
    ),
    "hour-groups": (
        "SELECT EXTRACT(HOUR FROM seen) AS h, count(*) AS c FROM shapes"
        " GROUP BY 1 ORDER BY h NULLS LAST",
        "ii", True, None, None,
    ),
    "floor-buckets": (
        "SELECT FLOOR(w / 0.25) AS b, count(*) AS c, min(id) AS lo FROM shapes GROUP BY 1",
        "fii", False, None, None,
    ),
    "checked-division": (
        "SELECT id, 1.0 / w AS r, FLOOR(w) AS f FROM shapes WHERE w <> 0 ORDER BY id",
        "iff", True, None, None,
    ),
    "division-by-zero": (
        "SELECT id, 1.0 / w AS r FROM shapes",
        "if", False, ("division by zero", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO", "22012"), None,
    ),
    "distances-of-every-family": (
        f"SELECT id, ST_Distance({G}, ST_GeomFromText('POINT (2 1)')) AS dp,"
        f" ST_Distance(ST_GeomFromText('POLYGON ((5 5, 9 5, 9 9, 5 9, 5 5))'), {G}) AS dq,"
        f" ST_DWithin({G}, ST_GeomFromText('POINT (2 1)'), 1.5) AS w FROM plain ORDER BY id",
        "iffb", True, None, None,
    ),
    "pair-distances-of-every-family": (
        "SELECT a.id AS a, b.id AS b,"
        " ST_Distance(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom)) AS d,"
        " ST_DWithin(ST_GeomFromWKB(b.geom), ST_GeomFromWKB(a.geom), 2.0) AS w"
        " FROM plain a JOIN knots b ON a.id % 5 = b.id",
        "iifb", False, None, None,
    ),
    "nearest-from-every-family": (
        "SELECT a.id, ST_Distance(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom)) AS d"
        " FROM plain a JOIN knots b"
        " ON ST_KNN(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom), 2, FALSE)",
        "if", False, None, None,
    ),
    "nearest-to-every-family": (
        "SELECT a.id, ST_Distance(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom)) AS d"
        " FROM knots a JOIN plain b"
        " ON ST_KNN(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom), 2, FALSE)",
        "if", False, None,
        ("a target index holds Point, LineString, Polygon or MultiPolygon rows", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "two-reads-equi-join": (
        f"SELECT a.id, ST_X(ST_Centroid(ST_GeomFromWKB(a.geom))) AS ax,"
        f" ST_GeometryType(ST_GeomFromWKB(b.geom)) AS bt, EXTRACT(YEAR FROM b.seen) AS yr"
        f" FROM shapes a JOIN shapes b ON a.id = b.id WHERE a.id % 2 = 0",
        "icti", False, None, None,
    ),
    # Geometry ordering uses EMPTY, box-centre Hilbert hash, SRID, Z/M and bytes.
    # Sorting Z/M records cannot use a decoder that projects them to XY.

    "order-by-geometry": (
        f"SELECT id FROM flat ORDER BY {G}, id",
        "i", True, None, None,
    ),
    "order-by-geometry-desc-top": (
        f"SELECT id, ST_NPoints({G}) AS n FROM flat ORDER BY {G} DESC NULLS FIRST, id LIMIT 12",
        "ii", True, None, None,
    ),
    "order-by-geometry-window-peers": (
        f"SELECT id, dense_rank() OVER (ORDER BY {C}) AS c,"
        f" rank() OVER (ORDER BY {V} DESC NULLS LAST) AS v,"
        f" row_number() OVER (ORDER BY {G} NULLS FIRST, id) AS g FROM flat ORDER BY id",
        "iiii", True, None, None,
    ),
    "order-by-joined-centroid": (
        "SELECT a.id AS a, b.id AS b FROM shapes a JOIN plain b ON a.id = b.id + 1"
        " ORDER BY ST_Centroid(ST_GeomFromWKB(b.geom)) DESC, a.id",
        "ii", True, None, None,
    ),
    "order-by-line-count-bytes": (
        f"SELECT id FROM lines ORDER BY {G}, id",
        "i", True, None, None,
    ),
    "order-by-line-count-bytes-desc-top": (
        f"SELECT id FROM lines ORDER BY {G} DESC, id LIMIT 5",
        "i", True, None, None,
    ),
    "order-by-line-count-bytes-window": (
        f"SELECT id, rank() OVER (ORDER BY {G}) AS k,"
        f" row_number() OVER (ORDER BY {G} DESC, id) AS r FROM lines ORDER BY id",
        "iii", True, None, None,
    ),
    "order-by-geometry-with-z-or-m": (
        f"SELECT id FROM shapes ORDER BY {G}, id",
        "i", True, None, ("would keep the Z or M ordinates", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "set-srid-source-labels": (
        f"SELECT id, ST_SetSRID({G}, 4326) AS a, ST_SetSRID({G}, -1) AS b,"
        f" ST_SetSRID({G}, 999999) AS c, ST_SetSRID({G}, 1000000) AS d,"
        f" ST_SetSRID({G}, 2147483647) AS e, ST_SetSRID({G}, -2147483648) AS f,"
        f" ST_SetSRID({G}, 0) AS z, ST_SetSRID({G}, NULL) AS n FROM flat ORDER BY id",
        "igggggggg", True, None, None,
    ),
    "set-srid-source-labels-edges": (
        f"SELECT id, ST_SetSRID({G}, 4326) AS a, ST_SetSRID({G}, -1) AS b,"
        f" ST_SetSRID({G}, 1000000) AS d, ST_SetSRID({G}, 0) AS z,"
        f" ST_SetSRID({G}, NULL) AS n FROM edges ORDER BY id",
        "iggggg", True, None, None,
    ),
    "set-srid-non-finite-point": (
        "SELECT id, payload, ST_SetSRID(ST_MakePoint(x, y), 4326) AS c FROM ordinates ORDER BY payload",
        "itg", True, None, None,
    ),
    "set-srid-computed": (
        f"SELECT id, ST_SetSRID({C}, 4326) AS c, ST_SetSRID({V}, 3857) AS v,"
        f" ST_Area(ST_SetSRID(ST_Buffer({G}, 0.5), 4326)) AS b FROM flat ORDER BY id",
        "icga", True, None, None,
    ),
    "set-srid-relabel": (
        f"SELECT id, ST_SetSRID(ST_SetSRID({G}, 4326), 0) AS z,"
        f" ST_SetSRID(ST_SetSRID({G}, 4326), 3857) AS t,"
        f" ST_SetSRID(ST_SetSRID({G}, 4326), 4326) AS s FROM flat ORDER BY id",
        "iggg", True, None, None,
    ),
    "set-srid-constants": (
        f"SELECT id, ST_SetSRID(ST_GeomFromText('POINT(1 2)'), 4326) AS p,"
        f" ST_SetSRID(ST_GeomFromText('{LABELED_SQUARE}'), 1000000) AS q FROM flat ORDER BY id",
        "igg", True, None, None,
    ),
    "set-srid-measures": (
        f"SELECT id, ST_X(ST_SetSRID({C}, 4326)) AS x, ST_Area(ST_SetSRID({G}, 4326)) AS a,"
        f" ST_NPoints(ST_SetSRID({G}, 4326)) AS n, ST_IsEmpty(ST_SetSRID({G}, 3857)) AS e,"
        f" GeometryType(ST_SetSRID({G}, 4326)) AS t FROM flat ORDER BY id",
        "icfibt", True, None, None,
    ),
    "set-srid-measure-predicates": (
        f"SELECT id, ST_DWithin(ST_SetSRID({G}, 3857), {LABELED_ORIGIN_3857}, 3) AS d,"
        f" ST_Distance(ST_SetSRID({G}, 3857), {LABELED_ORIGIN_3857}) AS m FROM flat ORDER BY id",
        "ibf", True, None, None,
    ),
    "set-srid-intersects": (
        f"SELECT id, ST_Intersects(ST_SetSRID({G}, 4326), {LABELED_SQUARE_4326}) AS i,"
        f" ST_Contains({LABELED_SQUARE_4326}, ST_SetSRID({G}, 4326)) AS c"
        " FROM join_polygon_nullable ORDER BY id",
        "ibb", True, None, None,
    ),
    "set-srid-filter-top": (
        f"SELECT id, ST_SetSRID({G}, 4326) AS g FROM join_point_nullable"
        f" WHERE ST_Intersects(ST_SetSRID({G}, 4326), {LABELED_SQUARE_4326}) ORDER BY id DESC LIMIT 3",
        "ig", True, None, None,
    ),
    "set-srid-order-key": (
        f"SELECT id FROM flat ORDER BY ST_SetSRID({G}, 4326), id",
        "i", True, None, None,
    ),
    "set-srid-with-z-or-m": (
        f"SELECT id, ST_SetSRID({G}, 4326) AS g FROM shapes ORDER BY id",
        "ig", True, None, ("would keep the Z or M ordinates", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "set-srid-mixed-with-unlabeled": (
        f"SELECT id FROM flat WHERE ST_DWithin(ST_SetSRID({G}, 4326), ST_GeomFromText('POINT(1 2)'), 1)",
        "i", False, MIXED_SRID, None,
    ),
    "set-srid-mixed-labels": (
        f"SELECT id, ST_DWithin(ST_SetSRID({G}, 4326), {LABELED_ORIGIN_3857}, 1) AS d FROM flat",
        "ib", False, MIXED_SRID, None,
    ),
    "set-srid-point-region-join": (
        "SELECT a.id AS a, b.id AS b FROM join_point_nullable a JOIN join_polygon_nullable b"
        " ON ST_Intersects(ST_SetSRID(ST_Centroid(ST_GeomFromWKB(a.geom)), 4326),"
        " ST_SetSRID(ST_Buffer(ST_GeomFromWKB(b.geom), 3.0), 4326))",
        "ii", False, None, None,
    ),
    "set-srid-source-point-region-join": (
        "SELECT a.id AS a, b.id AS b FROM join_point_required a JOIN join_polygon_required b"
        " ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        " ST_SetSRID(ST_Buffer(ST_GeomFromWKB(b.geom), 2.5), 4326))",
        "ii", False, None, None,
    ),
    "set-srid-source-point-polygon-join": (
        "SELECT a.id AS a, b.id AS b FROM join_point_nullable a JOIN covers b"
        " ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        " ST_SetSRID(ST_GeomFromWKB(b.geom), 4326))",
        "ii", False, None, None,
    ),
    "set-srid-mixed-join": (
        "SELECT a.id AS a, b.id AS b FROM join_point_required a JOIN covers b"
        " ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326), ST_GeomFromWKB(b.geom))",
        "ii", False, MIXED_SRID, None,
    ),
    "set-srid-wkb-column": (
        "SELECT id, ST_SetSRID(ST_GeomFromWKB(geom), 4326) AS g,"
        " ST_SetSRID(ST_SetSRID(ST_GeomFromWKB(geom), 4326), 3857) AS again,"
        " ST_SetSRID(ST_GeomFromWKB(geom), 0) AS unlabeled,"
        " ST_SetSRID(ST_GeomFromWKB(geom), NULL) AS missing"
        " FROM collections ORDER BY id",
        "igggg", True, None, None,
    ),
    "set-srid-collection-extract": (
        "SELECT id, ST_SetSRID(ST_CollectionExtract(ST_GeomFromWKB(geom), 3), 4326) AS g,"
        " ST_SetSRID(ST_CollectionExtract(ST_GeomFromWKB(geom), 3), 0) AS unlabeled,"
        " ST_SetSRID(ST_CollectionExtract(ST_GeomFromWKB(geom), 3), NULL) AS missing"
        " FROM collections ORDER BY id",
        "iggg", True, None, None,
    ),
    "set-srid-source-pair-dwithin-join": (
        "SELECT a.id AS a, b.id AS b FROM join_point_required a JOIN join_polygon_required b"
        " ON ST_DWithin(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        " ST_SetSRID(ST_GeomFromWKB(b.geom), 4326), 2.5)",
        "ii", False, None, None,
    ),
    "set-srid-row-pair": (
        f"SELECT id, ST_DWithin(ST_SetSRID({G}, 4326), ST_SetSRID({G}, 4326), 1) AS d FROM flat",
        "ib", False, None, None,
    ),
    "set-srid-source-pair-join": (
        "SELECT a.id AS a, b.id AS b FROM flat a JOIN flat b"
        " ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        " ST_SetSRID(ST_GeomFromWKB(b.geom), 4326))",
        "ii", False, None, ("decode-only family: unsupported geometry family MultiPoint", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "set-srid-source-pair-join-unlabeled": (
        "SELECT a.id AS a, b.id AS b FROM flat a JOIN flat b"
        " ON ST_Intersects(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom))",
        "ii", False, None, ("decode-only family: unsupported geometry family MultiPoint", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "set-srid-projected-pair": (
        "SELECT id, ST_DWithin(ST_SetSRID(g, 4326), ST_SetSRID(g, 4326), 1) AS w,"
        " ST_Distance(ST_SetSRID(g, 3857), ST_SetSRID(g, 3857)) AS d,"
        " ST_SetSRID(g, 4326) AS labeled, g AS original"
        " FROM (SELECT id, ST_GeomFromWKB(geom) AS g FROM flat) p ORDER BY id",
        "ibfgg", True, None, None,
    ),
    "set-srid-projected-join": (
        "SELECT a.id AS a, b.id AS b"
        " FROM (SELECT id, ST_GeomFromWKB(geom) AS g FROM join_point_nullable) a"
        " JOIN (SELECT id, ST_GeomFromWKB(geom) AS g FROM covers) b"
        " ON ST_Intersects(ST_SetSRID(a.g, 4326), ST_SetSRID(b.g, 4326))",
        "ii", False, None, None,
    ),
    # ST_Envelope(ST_Collect(...)): NULL, EMPTY and multipart members, keyless
    # and grouped, degenerate (Point and LineString) boxes, all-NULL and
    # zero-row inputs, a label, and HAVING and measures over the bounds.
    "collect-envelope-global": (
        f"SELECT ST_Envelope(ST_Collect({G})) AS g FROM flat",
        "g", False, None, None,
    ),
    "collect-envelope-grouped": (
        f"SELECT id % 4 AS k, ST_Envelope(ST_Collect({G})) AS g, COUNT(*) AS n"
        " FROM flat GROUP BY id % 4",
        "igi", False, None, None,
    ),
    "collect-envelope-degenerate": (
        f"SELECT k, ST_Envelope(ST_Collect({G})) AS g FROM (SELECT CASE WHEN id IN (1, 4, 15)"
        " THEN 1 WHEN id IN (6, 13) THEN 2 ELSE 3 END AS k, geom FROM flat"
        " WHERE id IN (1, 4, 6, 13, 15, 19)) q GROUP BY k",
        "ig", False, None, None,
    ),
    "collect-envelope-all-null": (
        f"SELECT ST_Envelope(ST_Collect({G})) AS g FROM flat WHERE id = 15",
        "g", False, None, None,
    ),
    "collect-envelope-zero-rows": (
        f"SELECT ST_Envelope(ST_Collect({G})) AS g FROM flat WHERE id > 100",
        "g", False, None, None,
    ),
    "collect-envelope-zero-groups": (
        f"SELECT id, ST_Envelope(ST_Collect({G})) AS g FROM flat WHERE id > 100 GROUP BY id",
        "ig", False, None, None, "none",
    ),
    "collect-envelope-labeled": (
        f"SELECT ST_Envelope(ST_Collect(ST_SetSRID({G}, 4326))) AS g FROM flat",
        "g", False, None, None,
    ),
    "collect-envelope-having": (
        f"SELECT id % 4 AS k, ST_XMin(ST_Envelope(ST_Collect({G}))) AS x0,"
        f" ST_Envelope(ST_Collect({G})) AS g FROM flat GROUP BY id % 4"
        f" HAVING ST_YMax(ST_Envelope(ST_Collect({G}))) < 40 ORDER BY k",
        "ifg", True, None, None,
    ),
    # Pin member order so captured signed-zero ties start with -0 and
    # captured NaN reductions start with a member without NaN.
    "collect-envelope-signed-zero": (
        "SELECT k, ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM (SELECT CASE"
        " WHEN payload IN ('a', 'e') THEN 1 ELSE 2 END AS k, x, y FROM ordinates"
        " WHERE payload IN ('a', 'e', 'b')) q GROUP BY k",
        "ig", False, None, None,
    ),
    "collect-envelope-signed-zero-point": (
        "SELECT ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM ordinates"
        " WHERE payload = 'e'",
        "g", False, None, None,
    ),
    "collect-envelope-signed-zero-tie": (
        "SELECT ST_Envelope(ST_Collect(p)) AS g FROM (SELECT CASE WHEN payload = 'b'"
        " THEN ST_MakePoint(0::float8, y) ELSE ST_MakePoint(x, y) END AS p FROM ordinates"
        " WHERE payload IN ('a', 'b', 'e') ORDER BY payload DESC) q",
        "g", False, None, None,
    ),
    "collect-envelope-nan": (
        "SELECT ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM (SELECT x, y"
        " FROM ordinates WHERE payload IN ('a', 'b', 'i') ORDER BY payload) q",
        "g", False, None, None,
    ),
    "collect-envelope-every-nan": (
        "SELECT ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM (SELECT x, y"
        " FROM ordinates WHERE payload IN ('g', 'i') ORDER BY payload DESC) q",
        "g", False, None, None,
    ),
    # The captured envelope preserves the collection of EMPTY members.
    "collect-envelope-all-empty": (
        f"SELECT ST_Envelope(ST_Collect({G})) AS g FROM flat WHERE id IN (4, 13)",
        "g", False, None, (None, "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH"),
    ),
    "collect-envelope-z": (
        f"SELECT ST_Envelope(ST_Collect({G})) AS g FROM shapes WHERE id = 16",
        "g", False, None, (None, "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
    ),
    "collect-envelope-collection": (
        f"SELECT ST_Envelope(ST_Collect({G})) AS g FROM collections",
        "g", False, None,
        ("unsupported geometry family GeometryCollection", "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH"),
    ),
}

for left in ("point", "polygon"):
    for right in ("point", "polygon"):
        a = "join_point_nullable" if left == "point" else "covers"
        b = "join_point_nullable" if right == "point" else "covers"
        CASES[f"set-srid-declared-{left}-{right}-join"] = (
            f"SELECT a.id AS a, b.id AS b FROM {a} a JOIN {b} b"
            " ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
            " ST_SetSRID(ST_GeomFromWKB(b.geom), 4326))",
            "ii", False, None, None,
        )
CASES.update({
    "set-srid-row-distance": (
        "SELECT id, ST_Distance(ST_SetSRID(ST_GeomFromWKB(a), 4326),"
        " ST_SetSRID(ST_GeomFromWKB(b), 4326)) AS d FROM tracks",
        "if", False, None, None,
    ),
    "set-srid-projected-knn": (
        "SELECT a.id AS a, b.id AS b, ST_Distance(ST_SetSRID(a.g, 4326),"
        " ST_SetSRID(b.g, 4326)) AS d"
        " FROM (SELECT id, ST_GeomFromWKB(geom) AS g FROM join_point_nullable) a"
        " JOIN (SELECT id, ST_GeomFromWKB(geom) AS g FROM join_polygon_nullable) b ON ST_KNN("
        "ST_SetSRID(a.g, 4326), ST_SetSRID(b.g, 4326), 2, FALSE)",
        "iif", False, None, None,
    ),
    "set-srid-source-knn": (
        "SELECT a.id AS a, b.id AS b, ST_Distance("
        "ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        "ST_SetSRID(ST_GeomFromWKB(b.geom), 4326)) AS d"
        " FROM join_point_nullable a JOIN join_polygon_nullable b ON ST_KNN("
        "ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        "ST_SetSRID(ST_GeomFromWKB(b.geom), 4326), 2, FALSE)",
        "iif", False, None, None,
    ),
})

# The `labeled` table a registered case reads: this query's ISO WKB result,
# registered in the engine's session as Geometry of its SRID; PostgreSQL
# reads it as a CTE.
REGISTERED_LABELED = f"SELECT id, ST_SetSRID({G}, 4326) AS g FROM flat"
LABELED_G = "ST_GeomFromWKB(g)"
# name -> (sql over `labeled`, column kinds, ordered, error, refusal)
REGISTERED_CASES = {
    "set-srid-registered-rows": (
        f"SELECT id, {LABELED_G} AS g, ST_SetSRID({LABELED_G}, 3857) AS t FROM labeled ORDER BY id",
        "igg", True, None, None,
    ),
    "set-srid-registered-predicate": (
        f"SELECT id FROM labeled WHERE ST_DWithin({LABELED_G}, {LABELED_SQUARE_4326}, 1)",
        "i", False, None, None,
    ),
    "set-srid-registered-row-pair": (
        "SELECT id FROM labeled WHERE ST_DWithin(ST_SetSRID(g, 3857), ST_SetSRID(g, 3857), 1)",
        "i", False, None, None,
    ),
    "set-srid-registered-pair-values": (
        "SELECT id, ST_DWithin(ST_SetSRID(g, 3857), ST_SetSRID(r, 3857), 1) AS w,"
        " ST_Distance(ST_SetSRID(g, 0), ST_SetSRID(r, 0)) AS d,"
        " ST_SRID(g) AS original, ST_SRID(ST_SetSRID(g, 3857)) AS labeled, ST_SRID(ST_SetSRID(g, 0)) AS zero"
        " FROM labeled ORDER BY id",
        "ibmiii", True, None, None,
    ),
    "set-srid-registered-projected-pair": (
        "SELECT id, ST_DWithin(ST_SetSRID(h, 3857), ST_SetSRID(r, 3857), 1) AS w,"
        " ST_Distance(ST_SetSRID(h, 0), ST_SetSRID(r, 0)) AS d"
        " FROM (SELECT id, g AS h, r FROM labeled) p ORDER BY id",
        "ibm", True, None, None,
    ),
    "set-srid-registered-dwithin-join": (
        "SELECT a.id AS a, b.id AS b FROM labeled a JOIN labeled b ON"
        " ST_DWithin(ST_SetSRID(a.g, 3857), ST_SetSRID(b.r, 3857), 1)",
        "ii", False, None, None,
    ),
    "set-srid-registered-knn": (
        "SELECT a.id AS a, b.id AS b, ST_Distance(ST_SetSRID(a.g, 3857),"
        " ST_SetSRID(b.r, 3857)) AS d FROM labeled a JOIN labeled b ON"
        " ST_KNN(ST_SetSRID(a.g, 3857), ST_SetSRID(b.r, 3857), 2, FALSE) WHERE a.id = 19",
        "iim", False, None, None,
    ),
    "set-srid-registered-mixed-srid": (
        f"SELECT id FROM labeled WHERE ST_DWithin({LABELED_G}, ST_GeomFromText('POINT(1 2)'), 1)",
        "i", False, MIXED_SRID, None,
    ),
}
REGISTERED_CASES["set-srid-registered-projected-knn"] = (
    REGISTERED_CASES["set-srid-registered-knn"][0].replace(
        "FROM labeled a JOIN labeled b", "FROM (SELECT id, g, r FROM labeled) a JOIN (SELECT id, g, r FROM labeled) b"),
    "iim", False, None, None,
)
REGISTERED_PAIR_SOURCE = (
    f"SELECT id, ST_SetSRID(ST_Centroid({G}), 4326) AS g,"
    f" ST_SetSRID(ST_Centroid(ST_Envelope({G})), 4326) AS r FROM flat"
)
REGISTERED_SOURCES = {
    name: REGISTERED_PAIR_SOURCE if name in {
        "set-srid-registered-pair-values", "set-srid-registered-projected-pair",
        "set-srid-registered-dwithin-join", "set-srid-registered-knn",
        "set-srid-registered-projected-knn",
    } else REGISTERED_LABELED
    for name in REGISTERED_CASES
}
CASES.update(REGISTERED_CASES)


def _nearest(query: str, target: str, project: str) -> str:
    """PostgreSQL's spelling of `query JOIN target ON ST_KNN(a, b, 2, FALSE)`
    (`st_knn_lateral`)."""
    a, b = "ST_GeomFromWKB(a.geom)", "ST_GeomFromWKB(b.geom)"
    lateral = st_knn_lateral(a, b, 2, f"b.id, ST_Distance({a}, {b}) AS d", f"{target} b")
    return f"SELECT {project} FROM {query} a {lateral}"


def _bits(expression: str) -> str:
    """PostgreSQL's float8send hex of `expression`, for a `d` cell."""
    return f"encode(float8send({expression}), 'hex')"


L = f"ST_Length({G})"
TRACK_METRIC = "ST_Length(ST_MakeLine(ST_GeomFromWKB(a), ST_GeomFromWKB(b)))"

# name -> the query PostgreSQL answers for a case whose SQL uses the ST_KNN
# join (not a function of the SQL oracle) or has `d` cells; every other case runs as
# written.
REFERENCE_SQL = {
    "lengths": f"SELECT id, {_bits(L)} AS l, {_bits(f'{L} / 1000')} AS km FROM shapes ORDER BY id",
    "lengths-sorted": f"SELECT id, {_bits(f'{L} / 1000')} AS km FROM shapes WHERE {L} >= 0"
    f" ORDER BY {L} / 1000 DESC, id",
    "lengths-beside-pair-metric": f"SELECT id, {_bits(TRACK_METRIC)} AS d,"
    f" {_bits('ST_Length(ST_GeomFromWKB(path))')} AS l FROM tracks",
    "path-lengths": f"SELECT id, {_bits(PATH_LENGTH)} AS l, {_bits(f'{PATH_LENGTH} / 1000')} AS km"
    " FROM paths ORDER BY id",
    "lengths-of-nonlinear-operands": "SELECT id, " + ", ".join(
        f"{_bits(f'ST_Length({operand})')} AS {name}"
        for name, operand in NONLINEAR_OPERANDS.items()) + " FROM flat ORDER BY id",
    "set-srid-source-knn": "SELECT a.id, n.id, n.d FROM join_point_nullable a " + st_knn_lateral(
        "ST_SetSRID(ST_GeomFromWKB(a.geom), 4326)",
        "ST_SetSRID(ST_GeomFromWKB(b.geom), 4326)", 2,
        "b.id, ST_Distance(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326),"
        " ST_SetSRID(ST_GeomFromWKB(b.geom), 4326)) AS d", "join_polygon_nullable b"),
    "nearest-from-every-family": _nearest("plain", "knots", "a.id, n.d"),
    "nearest-to-every-family": _nearest("knots", "plain", "a.id, n.d"),
    **{
        # ST_GeomFromWKB of a geometry is that geometry (PostgreSQL warns
        # that it casts the operand to EWKB, then answers with it).
        name: f"WITH labeled AS ({REGISTERED_SOURCES[name]}) {sql.replace(LABELED_G, 'g')}"
        for name, (sql, *_) in REGISTERED_CASES.items()
    },
}

REFERENCE_SQL["set-srid-registered-knn"] = (
    f"WITH labeled AS ({REGISTERED_PAIR_SOURCE}) SELECT a.id, n.id, n.d FROM labeled a "
    + st_knn_lateral("ST_SetSRID(a.g, 3857)", "ST_SetSRID(b.r, 3857)", 2,
                     f"b.id, {_bits('ST_Distance(ST_SetSRID(a.g, 3857), ST_SetSRID(b.r, 3857))')} AS d",
                     "labeled b")
    + " WHERE a.id = 19"
)

REFERENCE_SQL["set-srid-registered-projected-knn"] = REFERENCE_SQL["set-srid-registered-knn"]

# Distances from a computed centroid differ from PostGIS's in the centroid's
# last bits, at coordinate scale: they compare as pair metrics.
for _name, _distance in (("set-srid-registered-pair-values", "ST_Distance(ST_SetSRID(g, 0), ST_SetSRID(r, 0))"),
                         ("set-srid-registered-projected-pair", "ST_Distance(ST_SetSRID(h, 0), ST_SetSRID(r, 0))")):
    REFERENCE_SQL[_name] = REFERENCE_SQL[_name].replace(_distance, _bits(_distance), 1)

REFERENCE_SQL["set-srid-projected-knn"] = (
    "SELECT a.id, n.id, n.d FROM (SELECT id, ST_GeomFromWKB(geom) AS g FROM join_point_nullable) a "
    + st_knn_lateral("ST_SetSRID(a.g, 4326)", "ST_SetSRID(b.g, 4326)", 2,
                     "b.id, ST_Distance(ST_SetSRID(a.g, 4326), ST_SetSRID(b.g, 4326)) AS d",
                     "(SELECT id, ST_GeomFromWKB(geom) AS g FROM join_polygon_nullable) b")
)


LA = "ST_GeomFromWKB(a)"
LB = "ST_GeomFromWKB(b)"
METRICS = (
    "SELECT id, <<ST_Length(ST_MakeLine(a, b))>> AS l, ST_Distance(a, b) AS d,"
    " ST_DWithin(a, b, 1.0) AS w, ST_Intersects(a, b) AS i"
)

BUFFERED_LITERAL = (
    "SELECT ST_Distance(ST_Buffer(ST_GeomFromText('POINT (0 0)'), w),"
    " ST_GeomFromText('POINT (0 0)')) AS i,"
    " ST_Distance(ST_Buffer(ST_GeomFromText('POINT (0 0)'), w),"
    " ST_GeomFromText('POINT (3 4)')) AS o FROM {}"
)

# name -> (SQL, column kinds) of the `legs` cases, all ordered; `<<x>>` marks a
# float8 `x` stored as bits: kind `m` is a pair metric, `k` that metric / 1000.
# A case named in ONE_ROW_EMPTY
# returns no row.
ONE_ROW_CASES = {
    # A table's own LIMIT 1 and LIMIT 0, and a filter on a key column, which
    # declares no uniqueness the planner reads.
    "one-row-limit-one": (
        f"SELECT <<ST_Length(ST_MakeLine({LA}, {LA})) / 1000>> AS r FROM legs ORDER BY id LIMIT 1",
        "k"),
    "one-row-limit-zero": (
        f"SELECT <<ST_Length(ST_MakeLine({LA}, {LB})) / 1000>> AS r FROM legs ORDER BY id LIMIT 0",
        "k"),
    "one-row-key-filter": (
        f"SELECT id, <<ST_Length(ST_MakeLine({LA}, {LB}))>> AS l, ST_Distance({LA}, {LB}) AS d"
        " FROM legs WHERE id = 1", "imf"),
    # One row of every operand kind: present, NULL, EMPTY, equal Points, both
    # NULL; and a relation of no row.
    **{
        f"one-row-metrics-from-{first}": (
            f"{METRICS} FROM (SELECT id, {LA} AS a, {LB} AS b FROM legs WHERE id >= {first}"
            " ORDER BY id LIMIT 1) s", "imfbb")
        for first in (1, 2, 3, 4, 6, 7)
    },
    "one-row-metrics-limit-zero": (
        f"{METRICS} FROM (SELECT id, {LA} AS a, {LB} AS b FROM legs ORDER BY id LIMIT 0) s",
        "imfbb"),
    "one-row-distance-filter-limit-zero": (
        f"SELECT COUNT(*) AS n FROM (SELECT {LA} AS a, {LB} AS b FROM legs ORDER BY id LIMIT 0) s"
        " WHERE ST_Distance(a, b) < 1 OR ST_Length(ST_MakeLine(a, b)) > 1", "i"),
    "one-row-filter": (
        f"SELECT COUNT(*) AS n FROM (SELECT {LA} AS a, {LB} AS b FROM legs ORDER BY id LIMIT 1) s"
        " WHERE ST_DWithin(a, b, 5.0)", "i"),
    # Two one-row relations joined: the second is broadcast to the first.
    "one-row-join-of-two": (
        "SELECT <<ST_Length(ST_MakeLine(x.a, y.b))>> AS l, ST_Distance(x.a, y.b) AS d,"
        " ST_Intersects(x.a, y.b) AS i"
        f" FROM (SELECT {LA} AS a FROM legs ORDER BY id LIMIT 1) x,"
        f" (SELECT {LB} AS b FROM legs WHERE id >= 5 ORDER BY id LIMIT 1) y", "mfb"),
    # A one-row relation's Point broadcast to every row, and a literal: a
    # constant end of ST_MakeLine is the same Point on every row.
    "one-row-broadcast-end": (
        "SELECT l.id, <<ST_Length(ST_MakeLine(ST_GeomFromWKB(l.a), s.b))>> AS l,"
        " ST_Distance(ST_GeomFromWKB(l.a), s.b) AS d FROM legs l,"
        f" (SELECT {LB} AS b FROM legs ORDER BY id LIMIT 1) s ORDER BY l.id", "imf"),
    "one-row-literal-end": (
        f"SELECT id, <<ST_Length(ST_MakeLine({LA}, ST_GeomFromText('POINT (1 1)')))>> AS l,"
        f" <<ST_Length(ST_MakeLine(ST_GeomFromText('POINT (1 1)'), {LB}))>> AS r"
        " FROM legs ORDER BY id", "imm"),
    # One row has one ST_Buffer distance: a column's value, or NULL.
    **{
        f"one-row-buffer-from-{first}": (
            "SELECT ST_Area(ST_Buffer(a, w)) AS r"
            f" FROM (SELECT {LA} AS a, w FROM legs WHERE id >= {first} ORDER BY id LIMIT 1) s",
            "a")
        for first in (4, 5)
    },
    # The buffer of a constant by one row's distance is that row's value,
    # measured against a constant: over a LIMIT 1 (a distance, a NULL one, no
    # row) and over an Aggregate without keys.
    **{
        f"one-row-buffer-of-literal-from-{first}": (BUFFERED_LITERAL.format(
            f"(SELECT w FROM legs WHERE id >= {first} ORDER BY id LIMIT 1) s"), "fa")
        for first in (1, 4, 7)
    },
    "one-row-buffer-of-literal-aggregate": (
        BUFFERED_LITERAL.format("(SELECT AVG(w) AS w FROM legs) s"), "fa"),
}
ONE_ROW_EMPTY = {"one-row-limit-zero", "one-row-metrics-from-7", "one-row-metrics-limit-zero",
                 "one-row-buffer-of-literal-from-7"}
for _name, (_sql, _kinds) in ONE_ROW_CASES.items():
    CASES[_name] = (_sql.replace("<<", "").replace(">>", ""), _kinds, True, None, None,
                    "none" if _name in ONE_ROW_EMPTY else "some")
    REFERENCE_SQL[_name] = re.sub(r"<<(.*?)>>", lambda m: _bits(m.group(1)), _sql)


PAIR_DISTANCE = "ST_Area(ST_Buffer(ST_GeomFromWKB(x.a), y.w))"
PAIR_ROWS = "legs x JOIN (SELECT id, 0.5::float8 AS w FROM legs ORDER BY id LIMIT 1) y ON x.id = y.id"
PAIR_BUFFER_CASES = {
    "pair-buffer-inner": (f"SELECT x.id, {PAIR_DISTANCE} AS a FROM {PAIR_ROWS}", "ia", False),
    "pair-buffer-inner-reversed": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM"
        " (SELECT id, 0.5::float8 AS w FROM legs ORDER BY id LIMIT 1) y JOIN legs x ON x.id = y.id",
        "ia", False),
    "pair-buffer-both-one": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM"
        " (SELECT id, a FROM legs ORDER BY id LIMIT 1) x JOIN"
        " (SELECT id, 0.5::float8 AS w FROM legs ORDER BY id LIMIT 1) y ON x.id = y.id",
        "ia", True),
    "pair-buffer-left": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM {PAIR_ROWS.replace(' JOIN ', ' LEFT JOIN ')}",
        "ia", False),
    "pair-buffer-left-multirow-literal": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM legs x LEFT JOIN"
        " (SELECT id, 0.5::float8 AS w FROM legs) y ON x.id = y.id", "ia", False),
    "pair-buffer-left-distance-on": (
        f"SELECT x.id, y.id AS matched FROM legs x LEFT JOIN"
        " (SELECT id, 0.5::float8 AS w FROM legs WHERE id < 3) y"
        f" ON x.id = y.id AND {PAIR_DISTANCE} > 0", "ii", True),
    "pair-buffer-left-one-distance-on": (
        f"SELECT x.id, y.id AS matched FROM {PAIR_ROWS.replace(' JOIN ', ' LEFT JOIN ')}"
        f" AND {PAIR_DISTANCE} > 0", "ii", False),
    "pair-buffer-global-aggregate": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM legs x JOIN"
        " (SELECT MIN(id) AS id, 0.5::float8 AS w FROM legs) y ON x.id = y.id",
        "ia", False),
    "pair-buffer-aggregate-argument": (
        f"SELECT MAX({PAIR_DISTANCE}) AS a FROM {PAIR_ROWS}", "a", False),
    "pair-buffer-where": (
        f"SELECT x.id FROM {PAIR_ROWS} WHERE {PAIR_DISTANCE} > 0", "i", False),
    "pair-buffer-multirow-literal": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM legs x JOIN"
        " (SELECT id, 0.5::float8 AS w FROM legs) y ON x.id = y.id", "ia", True),
    "pair-buffer-broadcast": (
        f"SELECT x.id, {PAIR_DISTANCE} AS a FROM legs x CROSS JOIN"
        " (SELECT 0.5::float8 AS w FROM legs ORDER BY id LIMIT 1) y", "ia", True),
}
for _name, (_sql, _kinds, _admitted) in PAIR_BUFFER_CASES.items():
    CASES[_name] = (_sql, _kinds, False, None,
                    None if _admitted else ("distance", None))


for _label, _form in (("makepoint", "ST_MakePoint(x,y)"), ("point", "ST_Point(x,y)"),
                       ("srid-zero", "ST_Point(x,y,0)"), ("scalar-y", "ST_MakePoint(x,2)"),
                       ("scalar-x", "ST_Point(1,y)"), ("coerced", "ST_Point(id,y)"),
                       ("srid-null", "ST_Point(x,y,NULL)")):
    _name = "constructor-" + _label
    CASES[_name] = (
        f"SELECT id,payload,x,y,{_form} AS g,ST_X({_form}) AS gx,ST_Y({_form}) AS gy,"
        f" ST_IsEmpty({_form}) AS e,ST_NPoints({_form}) AS n FROM ordinates ORDER BY payload",
        "itddgddbi", True, None, None)
    REFERENCE_SQL[_name] = CASES[_name][0].replace("id,payload,x,y,", f"id,payload,{_bits('x')},{_bits('y')},").replace(
        f"ST_X({_form}) AS gx", f"{_bits(f'ST_X({_form})')} AS gx").replace(
        f"ST_Y({_form}) AS gy", f"{_bits(f'ST_Y({_form})')} AS gy")

for _name, _from, _geometry in (
    ("case-source", "ordinates", "CASE WHEN id = 1 THEN ST_MakePoint(x,y) ELSE ST_GeomFromWKB(geom) END"),
    ("case-constructor", "ordinates", "CASE WHEN id = 1 THEN ST_GeomFromWKB(geom) ELSE ST_Point(x,y) END"),
    ("case-region", "ordinates", "CASE WHEN id = 1 THEN ST_Point(x,y) ELSE ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 0))') END"),
    ("case-null", "ordinates", "CASE WHEN id = 1 THEN ST_Point(x,y) END"),
    ("filter", "ordinates WHERE id <= 3", "ST_Point(x,y)"),
    ("cte", "(WITH c AS (SELECT id,payload,x AS a,y AS b FROM ordinates) SELECT id,payload,a AS x,b AS y FROM c) q", "ST_Point(x,y)"),
    ("fanout", "(SELECT a.id,a.payload,a.x,b.y FROM ordinates a LEFT JOIN ordinates b ON a.id=b.id) q", "ST_Point(x,y)"),
):
    CASES[f"constructor-{_name}"] = (
        f"SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM"
        f" (SELECT id,payload,{_geometry} AS g FROM {_from}) q", "itgbi", False, None, None)
    CASES[f"constructor-{_name}-topk"] = (
        f"SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM"
        f" (SELECT id,payload,x,y,{_geometry} AS g FROM {_from}) q"
        " ORDER BY payload,id,x,y LIMIT 7", "itgbi", False, None, None)

for _guard in ("CASE WHEN id = 1 THEN ST_X(ST_Point(x,1::float8 / (id-2)::float8)) ELSE 0::float8 END",
               "CASE WHEN id = 2 THEN ST_X(ST_Point(x,1::float8 / (id-2)::float8)) ELSE 0::float8 END"):
    _raising = "id = 2" in _guard
    CASES["constructor-guard" + ("-raises" if _raising else "")] = (
        f"SELECT id,payload,{_guard} AS v FROM ordinates", "itd", False,
        ("division by zero", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO", "22012") if _raising else None, None)
    REFERENCE_SQL["constructor-guard" + ("-raises" if _raising else "")] = (
        f"SELECT id,payload,{_bits(_guard)} AS v FROM ordinates")

CASES["constructor-spatial-join"] = (
    "SELECT a.id,a.payload,b.id AS target,ST_Point(a.x,a.y) AS g FROM ordinates a JOIN flat b"
    " ON ST_Intersects(ST_Point(a.x,a.y),ST_Buffer(ST_GeomFromWKB(b.geom),0.5)) WHERE a.id=1",
    "itig", False, None, None)

for _name, _guard in (("and", "id=1 AND"), ("or", "id=2 OR")):
    CASES[f"constructor-{_name}"] = (
        "SELECT id,payload,ST_Point(x,y) AS g FROM ordinates WHERE " + _guard +
        " ST_Y(ST_Point(x,1::float8 / (id-2)::float8)) < 0", "itg", False, None, None)
_constructor_qual = "ST_Y(ST_Point(x,1::float8/(id-2)::float8)) < 0"
_arithmetic_qual = "y/(id-3)::float8 + 1+1+1+1+1+1+1+1+1+1 > 100"
for _name, _quals in (("constructor-first", (_constructor_qual, _arithmetic_qual)),
                     ("arithmetic-first", (_arithmetic_qual, _constructor_qual))):
    CASES[f"constructor-qual-{_name}"] = (
        "SELECT payload FROM ordinates WHERE " + " AND ".join(_quals),
        "t", False, None, None, "none")
CASES["constructor-limit"] = (
    "SELECT id,payload,ST_Point(x,1::float8 / (id-2)::float8) AS g FROM ordinates ORDER BY payload LIMIT 2",
    "itg", True, None, None)
CASES["constructor-zero"] = (
    "SELECT id,payload,ST_Point(x,y) AS g FROM ordinates LIMIT 0", "itg", False, None, None, "none")

# Box ordinates add +0, since the sign of an equal zero box ordinate is a recorded
# difference from the SQL oracle (docs/implementation/postgis-differences.md).
# The SQL oracle's running box keeps a NaN only where it is the last ordinate read:
# the ring (xmin ymin, xmin ymax, xmax ymax, xmax ymin, xmin ymin) closes on
# its first ordinates, so a NaN only in the third or fourth argument leaves a
# finite XMin..YMax. Where an axis holds a NaN the box measures of those
# cases come from the Box model instead (IEEE 754-2019 minimum and maximum:
# NaN).
_ENVELOPE = "ST_MakeEnvelope(x1,y1,x2,y2)"
REFERENCE_DEFECTS: dict[str, str] = {}
for _label, _arguments, _defect in (
        ("columns", "x1,y1,x2,y2", False), ("srid-zero", "x1,y1,x2,y2,0", False),
        ("srid-null", "x1,y1,x2,y2,NULL", False), ("scalar", "0,y1,x2,4", True),
        ("coerced", "id,y1,x2,id", True), ("repeated", "x1,y1,x1,y1", False),
        ("repeated-swapped", "y1,x1,y1,x1", False)):
    _form = f"ST_MakeEnvelope({_arguments})"
    _name = "constructor-envelope-" + _label
    _measures = ",".join(f"{_m}({_form})+0::float8 AS {_m[3:].lower()}" for _m in ("ST_XMin", "ST_YMin", "ST_XMax", "ST_YMax"))
    CASES[_name] = (
        f"SELECT id,payload,x1,y1,x2,y2,{_form} AS g,ST_IsEmpty({_form}) AS e,ST_NPoints({_form}) AS n,"
        f"GeometryType({_form}) AS t,{_measures} FROM bounds ORDER BY payload",
        "itddddgbitdddd", True, None, None)
    _reference = CASES[_name][0].replace("x1,y1,x2,y2,", ",".join(_bits(_c) for _c in ("x1", "y1", "x2", "y2")) + ",", 1)
    _ordinates = [f"({_a})::float8" for _a in _arguments.split(",")[:4]]
    for _k, _m in enumerate(("ST_XMin", "ST_YMin", "ST_XMax", "ST_YMax")):
        _measure = f"{_m}({_form})+0::float8"
        _a, _b = _ordinates[_k % 2], _ordinates[_k % 2 + 2]
        _model = (f"CASE WHEN num_nulls({','.join(_ordinates)}) > 0 THEN NULL"
                  f" WHEN {_a} = 'NaN' OR {_b} = 'NaN' THEN 'NaN'::float8"
                  f" ELSE {'LEAST' if _k < 2 else 'GREATEST'}({_a},{_b}) END+0::float8")
        _reference = _reference.replace(_measure, _bits(_model if _defect else _measure))
    REFERENCE_SQL[_name] = _reference
    if _defect:
        REFERENCE_DEFECTS[_name] = (
            "ST_XMin..ST_YMax: PostGIS's running box keeps a NaN only where it is the ring's last"
            " ordinate; expected values are IEEE 754-2019 minimum and maximum (NaN for an axis"
            " holding a NaN)")

for _name, _geometry in (
    ("case-source", f"CASE WHEN id = 1 THEN {_ENVELOPE} ELSE ST_GeomFromWKB(geom) END"),
    ("case-point", f"CASE WHEN id <= 2 THEN {_ENVELOPE} ELSE ST_Point(x1,y1) END"),
    ("case-null", f"CASE WHEN id = 1 THEN {_ENVELOPE} END"),
    ("filter", _ENVELOPE),
    ("fanout", _ENVELOPE),
):
    _from = {"filter": "bounds WHERE id <= 3",
             "fanout": "(SELECT a.id,a.payload,a.x1,a.y1,b.x2,b.y2,a.geom FROM bounds a"
                       " LEFT JOIN bounds b ON a.id=b.id) q"}.get(_name, "bounds")
    CASES[f"constructor-envelope-{_name}"] = (
        f"SELECT id,payload,g,ST_NPoints(g) AS n FROM"
        f" (SELECT id,payload,{_geometry} AS g FROM {_from}) q", "itgi", False, None, None)
    CASES[f"constructor-envelope-{_name}-topk"] = (
        f"SELECT id,payload,g,ST_NPoints(g) AS n FROM"
        f" (SELECT id,payload,x1,y1,x2,y2,{_geometry} AS g FROM {_from}) q"
        " ORDER BY payload,id,x1,y1,x2,y2 LIMIT 7", "itgi", False, None, None)

_DISTANCE = f"ST_Distance({_ENVELOPE},ST_GeomFromText('POINT(1 2)'))"
for _name, _value, _rest, _error in (
    ("distance-raises", _DISTANCE, "",
     ("ptarray_contains_point called on unclosed ring", "CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED", "XX000")),
    ("distance-filter", _DISTANCE, " WHERE id NOT IN (5,9)", None),
    ("distance-case", f"CASE WHEN id NOT IN (5,9) THEN {_DISTANCE} END", "", None),
    ("distance-and", "0::float8", f" WHERE id = 1 AND {_DISTANCE} >= 0", None),
    ("distance-or", "0::float8", f" WHERE id IN (5,9) OR {_DISTANCE} >= 0", None),
    ("distance-limit", _DISTANCE, " ORDER BY payload LIMIT 3", None),
):
    _name = f"constructor-envelope-{_name}"
    CASES[_name] = (f"SELECT id,payload,{_value} AS v FROM bounds{_rest}", "itd", "LIMIT" in _rest, _error, None)
    REFERENCE_SQL[_name] = f"SELECT id,payload,{_bits(_value)} AS v FROM bounds{_rest}"
_POINT = "ST_GeomFromText('POINT(1 2)')"
_UNCLOSED = ("ptarray_contains_point called on unclosed ring", "CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED", "XX000")
for _form, _from in (
        ("projected", f"(SELECT id,payload,{_ENVELOPE} AS g FROM bounds) q"),
        ("subquery", f"(SELECT id,payload,{_ENVELOPE} AS g FROM bounds ORDER BY payload LIMIT 20) q")):
    for _call, _measure, _decided, _kinds in (
            ("distance", f"ST_Distance(g,{_POINT})", "0::float8", "itd"),
            ("dwithin", f"ST_DWithin(g,{_POINT},1)", "false", "itb")):
        for _suffix, _value, _error in (
                ("raises", _measure, _UNCLOSED),
                ("coalesce", f"COALESCE(CASE WHEN id IN (5,9) THEN {_decided} END,{_measure})", None)):
            _name = f"constructor-envelope-{_form}-{_call}-{_suffix}"
            CASES[_name] = (f"SELECT id,payload,{_value} AS v FROM {_from}", _kinds, False, _error, None)
            if _kinds == "itd":
                REFERENCE_SQL[_name] = f"SELECT id,payload,{_bits(_value)} AS v FROM {_from}"
# A per-row distance between two computed geometries has no stage implementation.
CASES["constructor-point-envelope-distance"] = (
    "SELECT id,payload,ST_Distance(ST_Point(x1,y1),ST_MakeEnvelope(x1,y1,x2,y2)) AS v FROM bounds"
    " WHERE id NOT IN (5,9)", "itd", False, None,
    ("a computed per-row operand pairs only in ST_Intersects and ST_Contains", None))

# Constructed Points joined to constructed Envelopes: over every bound, and
# over the finite and NULL bounds (no NaN or infinite ring). The region index
# over a NaN or infinite Envelope is a missing capability; PostgreSQL's
# answer stays stored beside the refusal.
NONFINITE_REGION_INDEX = ("with a non-finite X or Y", "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH")
for _predicate in ("ST_Intersects(ST_Point(a.x,a.y),ST_MakeEnvelope(b.x1,b.y1,b.x2,b.y2))",
                   "ST_Contains(ST_MakeEnvelope(b.x1,b.y1,b.x2,b.y2),ST_Point(a.x,a.y))"):
    for _bounds, _suffix in (("bounds", ""), ("(SELECT * FROM bounds WHERE id NOT IN (5,6,9))", "-finite")):
        _name = "constructor-point-envelope-" + ("intersects" if "Intersects" in _predicate else "contains") + _suffix
        CASES[_name] = (
            "SELECT a.id,a.payload,b.id AS target,b.payload AS label,ST_Point(a.x,a.y) AS p,"
            f"ST_MakeEnvelope(b.x1,b.y1,b.x2,b.y2) AS e FROM ordinates a JOIN {_bounds} b ON {_predicate}",
            "ititgg", False, None, None if _suffix else NONFINITE_REGION_INDEX)
# The same constructed Points forwarded to ST_Contains through a projected
# subquery field, ST_SetSRID, a CASE of two Points and a COALESCE of two
# Points (inline and projected), over the finite and NULL bounds.
_FINITE_BOUNDS = "(SELECT * FROM bounds WHERE id NOT IN (5,6,9))"
for _form, _from, _point in (
        ("projected", "(SELECT id,payload,ST_Point(x,y) AS p FROM ordinates) a", "a.p"),
        ("labeled", "ordinates a", "ST_SetSRID(ST_Point(a.x,a.y),0)"),
        ("case", "ordinates a", "CASE WHEN a.id = 1 THEN ST_Point(1,1) ELSE ST_Point(a.x,a.y) END"),
        ("coalesce", "ordinates a", "COALESCE(ST_Point(a.x,a.y),ST_Point(1,1))"),
        ("coalesce-projected", "(SELECT id,payload,COALESCE(ST_Point(x,y),ST_Point(1,1)) AS p FROM ordinates) a",
         "a.p")):
    CASES[f"constructor-point-envelope-contains-{_form}"] = (
        f"SELECT a.id,a.payload,b.id AS target,b.payload AS label FROM {_from}"
        f" JOIN {_FINITE_BOUNDS} b ON ST_Contains(ST_MakeEnvelope(b.x1,b.y1,b.x2,b.y2),{_point})",
        "itit", False, None, None)
CASES["constructor-envelope-zero"] = (
    f"SELECT id,payload,{_ENVELOPE} AS g FROM bounds LIMIT 0", "itg", False, None, None, "none")

# Typed columns a CASE or COALESCE selects between: name -> expression over `v`
# (the SQL both PostgreSQL and the cuGeo frontend read). The reference records
# the type PostgreSQL gives each expression, geometry typmod included, or the
# error it raises; crates/cases/tests/cases/case_reference_verdicts.rs holds
# cuGeo's outcome to it.
VERDICT_COLUMNS = (
    "flag boolean, p1 geometry(Point,4326), p2 geometry(Point,4326),"
    " q geometry(Polygon,4326), s geometry(Polygon,3857), g geography,"
    " b bytea, i int4, f float8, t text"
)
CASE_VERDICTS = {
    "same-typmod": "CASE WHEN v.flag THEN v.p1 ELSE v.p2 END",
    "coalesce-same-typmod": "COALESCE(v.p1, v.p2)",
    "without-else": "CASE WHEN v.flag THEN v.p1 END",
    "else-typed-null": "CASE WHEN v.flag THEN v.p1 ELSE NULL::geometry END",
    "else-untyped-null": "CASE WHEN v.flag THEN v.p1 ELSE NULL END",
    "coalesce-null": "COALESCE(v.p1, NULL)",
    "different-family": "CASE WHEN v.flag THEN v.p1 ELSE v.q END",
    "different-srid": "CASE WHEN v.flag THEN v.p1 ELSE v.s END",
    "coalesce-different-srid": "COALESCE(v.p1, v.s)",
    "geometry-then-bytea": "CASE WHEN v.flag THEN v.p1 ELSE v.b END",
    "bytea-then-geometry": "CASE WHEN v.flag THEN v.b ELSE v.p1 END",
    "geometry-geography": "CASE WHEN v.flag THEN v.p1 ELSE v.g END",
    "geography-geography": "CASE WHEN v.flag THEN v.g ELSE v.g END",
    "geography-bytea": "CASE WHEN v.flag THEN v.g ELSE v.b END",
    "bytea-bytea": "CASE WHEN v.flag THEN v.b ELSE v.b END",
    "geometry-int4": "CASE WHEN v.flag THEN v.p1 ELSE v.i END",
    "int4-geometry": "CASE WHEN v.flag THEN v.i ELSE v.p1 END",
    "geometry-float8": "CASE WHEN v.flag THEN v.p1 ELSE v.f END",
    "geometry-text": "CASE WHEN v.flag THEN v.p1 ELSE v.t END",
    "non-boolean-condition": "CASE WHEN v.i THEN v.p1 ELSE v.p2 END",
    "geometry-condition": "CASE WHEN v.p1 THEN v.p1 ELSE v.p2 END",
}


def _typmod_sql(expression: str) -> tuple[str, str]:
    """The statements that read `expression`'s statement modifier: the empty table, then the query."""
    return f"CREATE TEMP TABLE v ({VERDICT_COLUMNS})", f"SELECT {expression} AS c FROM v"


def _verdict_script(expression: str) -> str:
    return (
        f"CREATE TEMP TABLE v ({VERDICT_COLUMNS});"
        f" CREATE TEMP TABLE r AS SELECT {expression} AS c FROM v;"
    )


def _verdict_type_sql(expression: str) -> str:
    return (_verdict_script(expression) + " SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
            " WHERE attrelid = 'r'::regclass AND attname = 'c';")


def _day(value: int | None) -> int | None:
    """The Unix day of a timestamp: PostgreSQL's timestamp to date cast."""
    return None if value is None else value // 86_400_000_000


for table in JOIN_INPUTS:
    for consumer, expression in [
        ("buffer", "ST_Buffer(ST_GeomFromWKB({geom}), 0.001)"),
        ("centroid", "ST_Centroid(ST_GeomFromWKB({geom}))"),
    ]:
        for raw in (False, True):
            sql = f"""WITH picked AS (
  SELECT id AS key, payload{', geom AS raw' if raw else ''} FROM {table} WHERE id <= 3
), selector AS (
  SELECT CASE WHEN id = 4 THEN 1 ELSE id END AS key FROM {table} WHERE id <= 4
), geometry_source AS (
  SELECT id AS key, geom FROM {table} WHERE id <= 3 AND id <> 2
)
SELECT p.key, p.payload{', p.raw' if raw else ''}, {expression.format(geom='g.geom')} AS geom
FROM picked p JOIN selector s ON p.key = s.key
LEFT JOIN geometry_source g ON p.key = g.key"""
            kind = "c" if consumer == "centroid" else "s"
            CASES[f"{table}-{consumer}-{'raw' if raw else 'left'}"] = (
                sql, f"isx{kind}" if raw else f"is{kind}", False, None, None,
            )
        CASES[f"{table}-{consumer}-direct"] = (
            f"SELECT id AS key, payload, {expression.format(geom='geom')} AS geom"
            f" FROM {table} WHERE id <= 3", "isc" if consumer == "centroid" else "iss", False, None, None,
        )


for table in ("join_point_nullable", "join_polygon_nullable"):
    CASES[f"{table}-case-left"] = (
        f"""WITH picked AS (
  SELECT id AS key, payload, geom AS raw FROM {table} WHERE id <= 3
), selector AS (
  SELECT CASE WHEN id = 4 THEN 1 ELSE id END AS key FROM {table} WHERE id <= 4
), geometry_source AS (
  SELECT id AS key, geom FROM {table} WHERE id <= 3 AND id <> 2
)
SELECT p.key, p.payload, CASE WHEN p.key = 1 THEN ST_Centroid(ST_GeomFromWKB(g.geom))
  WHEN p.key = 2 THEN ST_GeomFromWKB(p.raw) ELSE ST_GeomFromWKB(g.geom) END AS geom
FROM picked p JOIN selector s ON p.key = s.key
LEFT JOIN geometry_source g ON p.key = g.key""",
        "isc", False, None, None,
    )
    CASES[f"{table}-case-null-page"] = (
        f"""WITH picked AS (
  SELECT id AS key, payload FROM {table} WHERE id <= 3
), selector AS (
  SELECT CASE WHEN id = 4 THEN 1 ELSE id END AS key FROM {table} WHERE id <= 4
), geometry_source AS (
  SELECT id AS key, geom FROM {table} WHERE id <= 3 AND id <> 2
)
SELECT p.key, p.payload, CASE WHEN p.key = 1 THEN ST_Centroid(ST_GeomFromWKB(g.geom))
  ELSE ST_GeomFromWKB(g.geom) END AS geom
FROM picked p JOIN selector s ON p.key = s.key
LEFT JOIN geometry_source g ON p.key = g.key""",
        "isc", False, None, None,
    )


def shapes_table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("geom", pa.binary()),
            pa.field("seen", pa.timestamp("us")),
            pa.field("day", pa.date32()),
            pa.field("w", pa.float64()),
        ]
    )
    columns = {
        "id": [i for i, _ in GEOMS],
        "geom": [g for _, g in GEOMS],
        "seen": pa.array([SEEN[i] for i, _ in GEOMS], pa.int64()).cast(pa.timestamp("us")),
        "day": pa.array([_day(SEEN[i]) for i, _ in GEOMS], pa.int32()).cast(pa.date32()),
        "w": [WEIGHT[i] for i, _ in GEOMS],
    }
    return pa.table(columns, schema=schema)


# The records with M ordinates (GeometryType names them with an M suffix).
M_ROWS = {3, 17}


def plain_table() -> pa.Table:
    """`shapes` without its XYM records."""
    table = shapes_table()
    keep = [i not in M_ROWS for i, _ in GEOMS]
    return table.filter(pa.array(keep))


# The records with Z or M ordinates.
ZM_ROWS = {2, 3, 16, 17}


def flat_table() -> pa.Table:
    """`shapes` without its records with Z or M ordinates."""
    table = shapes_table()
    return table.filter(pa.array([i not in ZM_ROWS for i, _ in GEOMS]))


def knots_table() -> pa.Table:
    schema = pa.schema(
        [pa.field("id", pa.int64()), pa.field("geom", pa.binary()), pa.field("w", pa.float64())]
    )
    return pa.table(
        {
            "id": [i for i, _, _ in KNOTS],
            "geom": [g for _, g, _ in KNOTS],
            "w": [w for _, _, w in KNOTS],
        },
        schema=schema,
    )


def lines_table() -> pa.Table:
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("geom", pa.binary())])
    return pa.table({"id": [i for i, _ in LINES], "geom": [g for _, g in LINES]}, schema=schema)


def collections_table() -> pa.Table:
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("geom", pa.binary())])
    return pa.table({"id": [i for i, _ in COLLECTIONS], "geom": [g for _, g in COLLECTIONS]},
                    schema=schema)


def tracks_table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("a", pa.binary()),
            pa.field("b", pa.binary()),
            pa.field("path", pa.binary()),
        ]
    )
    return pa.table(
        {
            "id": [r[0] for r in TRACKS],
            "a": [wkb.point(r[1]) for r in TRACKS],
            "b": [wkb.point(r[2]) for r in TRACKS],
            "path": [r[3] for r in TRACKS],
        },
        schema=schema,
    )


def keyed_table(rows) -> pa.Table:
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("geom", pa.binary())])
    return pa.table({"id": [i for i, _ in rows], "geom": [g for _, g in rows]}, schema=schema)


def legs_table() -> pa.Table:
    def point(value):
        return None if value is None else wkb.point(value)

    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("a", pa.binary()),
            pa.field("b", pa.binary()),
            pa.field("w", pa.float64()),
        ]
    )
    return pa.table(
        {
            "id": [r[0] for r in LEGS],
            "a": [point(r[1]) for r in LEGS],
            "b": [point(r[2]) for r in LEGS],
            "w": [r[3] for r in LEGS],
        },
        schema=schema,
    )


def join_table(name: str) -> pa.Table:
    nullable, rows = JOIN_INPUTS[name]
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("payload", pa.string(), nullable=False),
            pa.field("geom", pa.binary(), nullable=nullable),
        ]
    )
    return pa.table(
        {
            "id": [r[0] for r in rows],
            "payload": [r[1] for r in rows],
            "geom": [r[2] for r in rows],
        },
        schema=schema,
    )


ORDINATES = [
    (1, "a", 1.0, 2.0), (1, "b", 3.0, 4.0), (2, "c", None, 2.0),
    (3, "d", 1.0, None), (4, "e", -0.0, 5e-324),
    (5, "f", 1.7976931348623157e308, -1.7976931348623157e308),
    (6, "g", NAN, NAN), (7, "h", float("inf"), -float("inf")),
    (8, "i", NAN, 2.0), (9, "j", None, None),
]


BOUNDS = [
    (1, "a", 0.0, 0.0, 4.0, 3.0), (1, "b", 3.0, 2.0, -1.0, 4.0), (2, "c", 2.0, 5.0, 2.0, 1.0),
    (3, "d", 1.0, 2.0, 1.0, 2.0), (4, "e", -0.0, 5e-324, 0.0, -5e-324),
    (5, "f", NAN, 2.0, 3.0, 4.0),
    (6, "g", float("inf"), -float("inf"), 1.7976931348623157e308, -1.7976931348623157e308),
    (7, "h", None, 1.0, 2.0, 3.0), (8, "i", 1.0, 2.0, 3.0, None), (9, "j", NAN, NAN, NAN, NAN),
    (10, "k", None, None, None, None),
]


def ordinate_geometry(row):
    return None if row[0] == 9 else wkb.point(wkb.EMPTY_POINT if row[0] == 4 else (1, 2))


FILES = {
    "ordinates.parquet": lambda: pa.table({
        "id": pa.array([r[0] for r in ORDINATES], pa.int64()),
        "payload": [r[1] for r in ORDINATES],
        "x": pa.array([r[2] for r in ORDINATES], pa.float64()),
        "y": pa.array([r[3] for r in ORDINATES], pa.float64()),
        "geom": [ordinate_geometry(row) for row in ORDINATES],
    }),
    "bounds.parquet": lambda: pa.table({
        "id": pa.array([r[0] for r in BOUNDS], pa.int64()),
        "payload": [r[1] for r in BOUNDS],
        **{name: pa.array([r[i] for r in BOUNDS], pa.float64())
           for i, name in enumerate(("x1", "y1", "x2", "y2"), 2)},
        "geom": [ordinate_geometry(row) for row in BOUNDS],
    }),
    "shapes.parquet": shapes_table,
    "plain.parquet": plain_table,
    "flat.parquet": flat_table,
    "knots.parquet": knots_table,
    "lines.parquet": lines_table,
    "tracks.parquet": tracks_table,
    "edges.parquet": lambda: keyed_table(EDGES),
    "paths.parquet": lambda: keyed_table(PATHS),
    "covers.parquet": lambda: keyed_table(COVERS),
    "legs.parquet": legs_table,
    "collections.parquet": collections_table,
    **{f"{name}.parquet": lambda name=name: join_table(name) for name in JOIN_INPUTS},
}


def _bytea(value: bytes | None) -> str:
    return "NULL" if value is None else f"decode('{value.hex()}', 'hex')"


def _timestamp(value: int | None) -> str:
    if value is None:
        return "NULL"
    # Whole days, then the microseconds of the day: each product is exact.
    days, rest = divmod(value, 86_400_000_000)
    return f"(TIMESTAMP '1970-01-01' + {days} * INTERVAL '1 day' + {rest} * INTERVAL '1 microsecond')"


def _load_statements() -> list[str]:
    values = ",".join("(" + ",".join(generate.sql_literal(v) for v in row) + "," +
                      _bytea(ordinate_geometry(row)) + ")" for row in ORDINATES)
    bounds = ",".join("(" + ",".join(generate.sql_literal(v) for v in row) + "," +
                      _bytea(ordinate_geometry(row)) + ")" for row in BOUNDS)
    knots = ",".join(
        f"({i}, {_bytea(g)}, {generate.sql_literal(w)})" for i, g, w in KNOTS
    )
    rows = ",".join(
        f"({i}, {_bytea(g)}, {_timestamp(SEEN[i])}, ({_timestamp(SEEN[i])})::date,"
        f" {generate.sql_literal(WEIGHT[i])})"
        for i, g in GEOMS
    )
    statements = [
        f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE; CREATE SCHEMA {SCHEMA};"
        f" CREATE TABLE {SCHEMA}.ordinates (id bigint, payload text, x float8, y float8, geom bytea);"
        f" INSERT INTO {SCHEMA}.ordinates VALUES {values};"
        f" CREATE TABLE {SCHEMA}.bounds (id bigint, payload text, x1 float8, y1 float8,"
        f" x2 float8, y2 float8, geom bytea);"
        f" INSERT INTO {SCHEMA}.bounds VALUES {bounds};"
        f" CREATE TABLE {SCHEMA}.shapes (id bigint, geom bytea, seen timestamp, day date, w float8);"
        f" INSERT INTO {SCHEMA}.shapes VALUES {rows};"
        f" CREATE TABLE {SCHEMA}.plain AS SELECT * FROM {SCHEMA}.shapes"
        f" WHERE id NOT IN ({', '.join(str(i) for i in sorted(M_ROWS))});"
        f" CREATE TABLE {SCHEMA}.flat AS SELECT * FROM {SCHEMA}.shapes"
        f" WHERE id NOT IN ({', '.join(str(i) for i in sorted(ZM_ROWS))});"
        f" CREATE TABLE {SCHEMA}.knots (id bigint, geom bytea, w float8);"
        f" INSERT INTO {SCHEMA}.knots VALUES {knots};"
        f" CREATE TABLE {SCHEMA}.lines (id bigint, geom bytea);"
        f" INSERT INTO {SCHEMA}.lines VALUES {','.join(f'({i}, {_bytea(g)})' for i, g in LINES)};"
        f" CREATE TABLE {SCHEMA}.tracks (id bigint, a bytea, b bytea, path bytea);"
        f" INSERT INTO {SCHEMA}.tracks VALUES {','.join(f'({i}, {_bytea(wkb.point(a))}, {_bytea(wkb.point(b))}, {_bytea(g)})' for i, a, b, g in TRACKS)};"
        f" CREATE TABLE {SCHEMA}.collections (id bigint, geom bytea);"
        f" INSERT INTO {SCHEMA}.collections VALUES {','.join(f'({i}, {_bytea(g)})' for i, g in COLLECTIONS)};"
        f" CREATE TABLE {SCHEMA}.legs (id bigint, a bytea, b bytea, w float8);"
        f" INSERT INTO {SCHEMA}.legs VALUES {','.join(f'({i}, {_bytea(None if a is None else wkb.point(a))}, {_bytea(None if b is None else wkb.point(b))}, {generate.sql_literal(w)})' for i, a, b, w in LEGS)};"
        + "".join(
            f" CREATE TABLE {SCHEMA}.{table} (id bigint, geom bytea);"
            f" INSERT INTO {SCHEMA}.{table} VALUES {','.join(f'({i}, {_bytea(g)})' for i, g in rows)};"
            for table, rows in (("edges", EDGES), ("covers", COVERS), ("paths", PATHS))
        )
    ]
    for table, (nullable, rows) in JOIN_INPUTS.items():
        values = ",".join(
            f"({i}, {generate.sql_literal(payload)}, {_bytea(geom)})"
            for i, payload, geom in rows
        )
        statements.append(
            f"CREATE TABLE {SCHEMA}.{table} (id bigint NOT NULL, payload text NOT NULL,"
            f" geom bytea{'' if nullable else ' NOT NULL'});"
            f" INSERT INTO {SCHEMA}.{table} VALUES {values};"
        )
    return statements


def _statement(sql: str) -> str:
    return f"SET search_path = {SCHEMA}, public;\n{sql};"


def _schema_sql(sql: str) -> str:
    return f"SET search_path = {SCHEMA}, public;\n{sql}\n\\gdesc\n"


SCHEMA_CASES = ("logical-geometry", "logical-unread")


def capture_sql(verdicts: list[dict]) -> str:
    """The recorded capture SQL, which the manifest's `capture_sha256` pins, in capture order: the loads,
    each case's query, the described cases, and each verdict's CTAS and, when it succeeds, its
    statement-modifier queries. `verdicts` is the stored `case_verdicts` record; a verdict that
    stores an error sent no statement-modifier query."""
    failed = {verdict["name"] for verdict in verdicts if "error" in verdict}
    statements = [*_load_statements(),
                  *(_statement(REFERENCE_SQL.get(name, spec[0])) for name, spec in CASES.items()),
                  *(_schema_sql(CASES[name][0]) for name in SCHEMA_CASES)]
    for name, expression in CASE_VERDICTS.items():
        statements += [_verdict_type_sql(expression), *(() if name in failed else _typmod_sql(expression))]
    return "\n".join(statements) + "\n"


def _exact_length(geometry: bytes | None) -> decimal.Decimal | None:
    """The exact LENGTH of a `paths` row to 60 digits: each segment's
    sqrt(dx^2 + dy^2) on the stored binary64 XY, summed (None for NULL)."""
    if geometry is None:
        return None
    with decimal.localcontext(decimal.Context(prec=60, Emax=10**6, Emin=-10**6)):
        total = decimal.Decimal(0)
        for line in _lines(geometry):
            for (x0, y0), (x1, y1) in zip(line, line[1:]):
                dx = decimal.Decimal(x1) - decimal.Decimal(x0)
                dy = decimal.Decimal(y1) - decimal.Decimal(y0)
                total += (dx * dx + dy * dy).sqrt()
        return total


def _lines(geometry: bytes) -> list[list[tuple[float, float]]]:
    """The XY vertex lists of a little-endian XY LineString or MultiLineString
    (none for any other family)."""
    family, = struct.unpack_from("<I", geometry, 1)
    if family == 2:
        count, = struct.unpack_from("<I", geometry, 5)
        return [list(struct.iter_unpack("<2d", geometry[9:9 + 16 * count]))]
    if family != 5:
        return []
    members, = struct.unpack_from("<I", geometry, 5)
    out, at = [], 9
    for _ in range(members):
        count, = struct.unpack_from("<I", geometry, at + 5)
        out.append(list(struct.iter_unpack("<2d", geometry[at + 9:at + 9 + 16 * count])))
        at += 9 + 16 * count
    return out


def _length_defects(text: str) -> tuple[str, list[int]]:
    """`path-lengths` rows with each infinite reference length whose exact
    length is finite replaced by the exact length rounded to binary64 (and its
    km by that / 1000),
    and those ids: the SQL oracle returns Infinity for a finite segment longer than
    about 1.34e154, a reference defect. Raises SystemExit unless every finite
    reference cell lies within the LENGTH tolerance of the exact length."""
    geometries = dict(PATHS)
    infinity = struct.pack(">d", math.inf).hex()
    rows, defects = [], []
    for line in text.splitlines():
        cells = line.split("\t")
        exact = _exact_length(geometries[int(cells[0])])
        if exact is not None:
            length = float(exact) if exact <= decimal.Decimal(sys.float_info.max) else math.inf
            for column, expected in ((1, length), (2, length / 1000)):
                reference, = struct.unpack(">d", bytes.fromhex(cells[column]))
                if cells[column] == infinity and math.isfinite(expected):
                    cells[column] = struct.pack(">d", expected).hex()
                    if column == 1:
                        defects.append(int(cells[0]))
                elif not (reference == expected or abs(reference - expected) <= 1e-13 * max(1.0, expected)):
                    raise SystemExit(f"path-lengths row {cells[0]}: PostGIS {reference!r} is not within"
                                     f" the LENGTH tolerance of the exact {expected!r}")
        rows.append("\t".join(cells))
    return "".join(row + "\n" for row in rows), defects


def _sql_files() -> dict[str, bytes]:
    """Every case's SQL file, which needs no reference."""
    return {f"{name}.sql": (spec[0] + "\n").encode() for name, spec in CASES.items()}


def _static_records() -> tuple[list, list]:
    """The manifest's case and verdict records without the reference's answers (a case's `error`
    and `reference_defects`, a verdict's type or error), which need no reference."""
    cases = [{"name": name, "kinds": kinds, "ordered": ordered,
              "refusal": None if refusal is None else {"reason": refusal[0], "code": refusal[1]},
              **({"reference_defect": REFERENCE_DEFECTS[name]} if name in REFERENCE_DEFECTS else {}),
              **({"registered": {"labeled": REGISTERED_SOURCES[name]}} if name in REGISTERED_CASES else {})}
             for name, (_, kinds, ordered, _, refusal, *_) in CASES.items()]
    verdicts = [{"name": name, "columns": VERDICT_COLUMNS, "expression": expression}
                for name, expression in CASE_VERDICTS.items()]
    return cases, verdicts


def _stored_names() -> set[str]:
    return {*FILES, *_sql_files(), "logical-schema.json",
            *(f"{name}.tsv" for name, spec in CASES.items() if spec[3] is None)}


RETAINED = FIXTURE.with_name("geometry-functions-retained")
RETAINED_CAPTURES = {
    "1159-reference-preflight.json": ("cases", ("-At",)),
    "1159-reference-schema.json": ("results", ("-A",)),
}
RETAINED_PREDICATES = {"and_inactive": "i=0 AND", "or_inactive": "i>0 OR", "and_active_empty": "i=2 AND"}
RETAINED_CASE_CONDITIONS = {"case_inactive": "i=0", "case_active_empty": "i=2", "case_active_point": "i=1"}
RETAINED_HOLDS = {
    "non-round or single-sided Buffer style": [
        "right_then_both", "both_then_right", "nondefault_cap", "nondefault_join", "nondefault_side",
        "nondefault_mitre", "nondefault_empty", "nondefault_null_geom"],
    "constant-folded statement": ["empty_domain", "empty_constant", "strict_false_constant"],
    "PostgreSQL catalog introspection": ["schema_overloads"],
}

# The projections' inputs, as (id, WKB) rows by table: `retained` is a registered native Point table
# of SRID 4326; the others are Parquet files whose WKB `g` is read as SRID 4326.
RETAINED_INPUTS = {
    "retained": [(1, wkb.point((0, 0))), (2, wkb.point(wkb.EMPTY_POINT)), (3, None)],
    "retained_wkb": [(1, wkb.line([(0, 0), (2, 0)])), (2, wkb.polygon([wkb.square(0, 0, 2, 2)]))],
    "retained_none": [],
}
RETAINED_FILES = ("retained_wkb", "retained_none")
RETAINED_GEOMETRY = {
    "ST_GeomFromText('POINT(0 0)',4326)": ("retained", 1),
    "ST_GeomFromText('POINT EMPTY',4326)": ("retained", 2),
    "NULL::geometry": ("retained", 3),
    "ST_GeomFromText('LINESTRING(0 0,2 0)',4326)": ("retained_wkb", 1),
    "ST_GeomFromText('POLYGON((0 0,2 0,2 2,0 2,0 0))',4326)": ("retained_wkb", 2),
}
RETAINED_SOURCE = {"retained": "ST_GeomFromWKB(g)", "retained_wkb": "ST_GeomFromWKB(g,4326)"}

# The three-row captures: `{columns}` and `{where}` of the capture's SQL.
RETAINED_ROWS = (
    "WITH input(i,g) AS (VALUES (1,ST_GeomFromText('POINT(0 0)',4326)),"
    "(2,ST_GeomFromText('POINT EMPTY',4326)),(3,NULL::geometry)) "
    "SELECT coalesce(json_agg(row_to_json(t) ORDER BY t.id),'[]'::json) FROM "
    "(SELECT i AS id, {columns} FROM input{where}) t;"
)
# The one-row captures of a Buffer over one geometry and a literal distance.
RETAINED_GRID = re.compile(
    r"WITH input\(i,g,d\) AS \(VALUES \(1,(?P<g>.+),(?P<d>1\.0::float8|NULL::float8)\)\) "
    r"SELECT coalesce\(json_agg\(row_to_json\(t\) ORDER BY t\.id\),'\[\]'::json\) FROM "
    r"\(SELECT i AS id, ST_AsEWKT\((?P<call>ST_Buffer\(g,d(?P<style>,(?:'[^']*'|NULL::text))?\))\) AS ewkt, "
    r"encode\(ST_AsEWKB\((?P=call)\),'hex'\) AS ewkb FROM input\) t;")
# name -> (style, columns, WHERE) of a three-row capture; `{c}` is the Buffer call.
RETAINED_MIXED = {
    "mixed_default_rows": ("quad_segs=8", "ewkb", ""),
    "mixed_invalid_rows": ("unknown=8", "ewkt", ""),
    "or_active_point": ("unknown=8", "bool", ""),
    "filtered_out": ("unknown=8", "ewkt", " WHERE i=0"),
    "projection_invalid": ("unknown=8", "ewkt", " WHERE i=1"),
}
# columns -> (the capture's, the projection's, kinds).
RETAINED_COLUMNS = {
    "ewkb": ("ST_AsEWKT({c}) AS ewkt, encode(ST_AsEWKB({c}),'hex') AS ewkb", "{c} AS ewkb", "it"),
    "ewkt": ("ST_AsEWKT({c}) AS ewkt", "ST_AsEWKT({c}) AS ewkt", "it"),
    "bool": ("(i<>1 OR {c} IS NOT NULL) AS value", "(i<>1 OR {c} IS NOT NULL) AS value", "ib"),
}
# name -> (style, columns) of a constant select over POINT(0 0).
RETAINED_CONSTANT = {
    "quad_suffix": ("quad_segs=8junk", "ewkb"),
    "quad_recover": ("quad_segs=bad quad_segs=8", "ewkb"),
    "mitre_bad": ("mitre_limit=garbage", "ewkb"),
    "miter_bad": ("miter_limit=garbage", "ewkb"),
    "unknown_then_valid": ("unknown=8 quad_segs=8", "ewkt"),
    "invalid_cap_then_valid": ("endcap=wrong endcap=round", "ewkt"),
}
RETAINED_CONSTANT_SQL = {
    "ewkb": "SELECT encode(ST_AsEWKB(ST_Buffer(ST_GeomFromText('POINT(0 0)',4326),1,'{style}')),'hex') AS ewkb;",
    "ewkt": "SELECT ST_AsEWKT(ST_Buffer(ST_GeomFromText('POINT(0 0)',4326),1,'{style}')) AS ewkt;",
}
# name -> (the capture's SQL, the projection, kinds, input, source ids of the capture's rows, Buffer
# column, the capture's header) of a schema capture. A `y` cell is the PostgreSQL name of the logical
# type of the projected column (`pg_typeof`).
RETAINED_SCHEMA = {
    "retained_schema": (
        "WITH input(id,g,r) AS (VALUES (1,ST_GeomFromText('POINT(0 0)',4326),1.0::float8),"
        "(2,ST_GeomFromText('POINT EMPTY',4326),1.0::float8),(3,NULL::geometry,1.0::float8)) "
        "SELECT id, pg_typeof(g)::text AS input_type, pg_typeof(r)::text AS radius_type, "
        "pg_typeof(ST_Buffer(g,r,'quad_segs=8'))::text AS result_type, "
        "ST_SRID(ST_Buffer(g,r,'quad_segs=8')) AS srid, "
        "encode(ST_AsEWKB(ST_Buffer(g,r,'quad_segs=8')),'hex') AS ewkb FROM input ORDER BY id;",
        "SELECT i AS id, ST_GeomFromWKB(g) AS input_type, 1.0::float8 AS radius_type, "
        "ST_Buffer(ST_GeomFromWKB(g),1.0::float8,'quad_segs=8') AS result_type, "
        "ST_SRID(ST_Buffer(ST_GeomFromWKB(g),1.0::float8,'quad_segs=8')) AS srid, "
        "ST_Buffer(ST_GeomFromWKB(g),1.0::float8,'quad_segs=8') AS ewkb FROM retained ORDER BY i",
        "iyyyit", "retained", [1, 2, 3], 5, "id|input_type|radius_type|result_type|srid|ewkb"),
    "invalid_empty_schema": (
        "WITH input(id,g) AS (VALUES (1,ST_GeomFromText('POINT EMPTY',4326)),(2,NULL::geometry)) "
        "SELECT id,pg_typeof(ST_Buffer(g,1,'unknown=8'))::text AS result_type,"
        "ST_AsEWKT(ST_Buffer(g,1,'unknown=8')) AS ewkt FROM input ORDER BY id;",
        "SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') AS result_type, "
        "ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8')) AS ewkt FROM retained WHERE i>1 ORDER BY i",
        "iyt", "retained", [2, 3], None, "id|result_type|ewkt"),
    "null_radius_schema": (
        "WITH input(id,g,r) AS (VALUES (1,ST_GeomFromText('POINT(0 0)',4326),NULL::float8)) "
        "SELECT id,pg_typeof(ST_Buffer(g,r,'unknown=8'))::text AS result_type,"
        "ST_AsEWKT(ST_Buffer(g,r,'unknown=8')) AS ewkt FROM input;",
        "SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),NULL::float8,'unknown=8') AS result_type, "
        "ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),NULL::float8,'unknown=8')) AS ewkt FROM retained "
        "WHERE i=1 ORDER BY i",
        "iyt", "retained", [1], None, "id|result_type|ewkt"),
    "null_style_schema": (
        "WITH input(id,g,s) AS (VALUES (1,ST_GeomFromText('POINT(0 0)',4326),NULL::text)) "
        "SELECT id,pg_typeof(ST_Buffer(g,1,s))::text AS result_type,ST_AsEWKT(ST_Buffer(g,1,s)) AS ewkt "
        "FROM input;",
        "SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,NULL::text) AS result_type, "
        "ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,NULL::text)) AS ewkt FROM retained WHERE i=1 ORDER BY i",
        "iyt", "retained", [1], None, "id|result_type|ewkt"),
    "invalid_where_false_unfolded": (
        "WITH input(id,g) AS MATERIALIZED (SELECT 1,ST_GeomFromText('POINT(0 0)',4326)) "
        "SELECT id, ST_AsEWKT(ST_Buffer(g,1,'unknown=8')) AS ewkt FROM input WHERE id=0;",
        "SELECT i AS id, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8')) AS ewkt FROM retained "
        "WHERE i=0 ORDER BY i",
        "it", "retained", [], None, "id|ewkt"),
    "invalid_zero_rows_unfolded": (
        "WITH input(id,g) AS MATERIALIZED (SELECT 1,ST_GeomFromText('POINT(0 0)',4326) WHERE false) "
        "SELECT id, ST_AsEWKT(ST_Buffer(g,1,'unknown=8')) AS ewkt FROM input;",
        "SELECT i AS id, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g,4326),1,'unknown=8')) AS ewkt "
        "FROM retained_none ORDER BY i",
        "it", "retained_none", [], None, "id|ewkt"),
}


def retained_records():
    """The stored capture records, each with its capture file and ordinal; reads no reference."""
    records = []
    for filename, (key, _) in RETAINED_CAPTURES.items():
        records.extend({"capture": filename, "ordinal": i + 1, "original": record}
                       for i, record in enumerate(json.loads((RETAINED / filename).read_bytes())[key]))
    return records


def retained_capture_sql() -> str:
    """The recorded capture SQL: every stored record's statement, in capture order."""
    return "".join(item["original"]["sql"] + "\n" for item in retained_records())


def _retained_error(record):
    """The manifest `error` of a capture that raised XX000, None for one that answered; ValueError
    for any other outcome."""
    if record["exit_code"] == 0:
        if record["sqlstate"] is not None or record["stderr"]:
            raise ValueError("retained projection error premise changed")
        return None
    failed = re.fullmatch(r"ERROR:  ([0-9A-Z]{5}): (.*)\nLOCATION:  .*\n", record["stderr"])
    if record["stdout"] or failed is None or failed[1] != record["sqlstate"] or failed[1] != INVALID_BUFFER_STYLE[2]:
        raise ValueError("retained projection error premise changed")
    return {"postgresql": {"sqlstate": failed[1], "message": failed[2]},
            "code": INVALID_BUFFER_STYLE[1], "sqlstate": INVALID_BUFFER_STYLE[2],
            "divergence": INVALID_BUFFER_STYLE[3]}


def _retained_json_rows(record, keys, ids):
    """The rows of a `json_agg` capture: dicts with exactly `keys` and the int ids `ids`, in order."""
    rows = json.loads(record["stdout"])
    if (not isinstance(rows, list) or any(not isinstance(row, dict) or set(row) != keys
                                          or type(row["id"]) is not int for row in rows)
            or [row["id"] for row in rows] != ids):
        raise ValueError("retained projection row schema or source rows changed")
    return rows


def _retained_psql_rows(record, header, count, ids=True):
    """The cells of a psql -A capture: `header`, `count` rows, `(N rows)`. An empty cell is NULL, and
    a leading id column holds the row's position."""
    lines = record["stdout"].split("\n")
    if lines != [header, *lines[1:1 + count], f"({count} row{'' if count == 1 else 's'})", ""] or \
            len(lines) != count + 3:
        raise ValueError("retained projection row schema or source rows changed")
    rows = [[cell or None for cell in line.split("|")] for line in lines[1:-2]]
    if any(len(row) != header.count("|") + 1 or (ids and row[0] != str(k + 1)) for k, row in enumerate(rows)):
        raise ValueError("retained projection row schema or source rows changed")
    return [row[1:] if ids else row for row in rows]


def _retained_cell(value) -> str:
    return "\\N" if value is None else str(value)


def retained_projection(record, predicate):
    """Project complete captured Boolean rows under one exact mixed-row SQL premise."""
    original = RETAINED_ROWS.format(
        columns=f"({predicate} ST_Buffer(g,1,'unknown=8') IS NOT NULL) AS value", where="")
    if record["sql"] != original or record["exit_code"] != 0 or record["sqlstate"] is not None or record["stderr"]:
        raise ValueError("retained projection SQL/input/error premise changed")
    rows = _retained_json_rows(record, {"id", "value"}, [1, 2, 3])
    if any(type(row["value"]) is not bool for row in rows):
        raise ValueError("retained projection row schema changed")
    projected = f"({predicate} ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') IS NOT NULL)"
    sql = f"SELECT i AS id, {projected} AS value FROM retained ORDER BY i\n"
    return sql.encode(), "".join(f"{row['id']}\t{str(row['value']).lower()}\n" for row in rows).encode()


def retained_case_projection(record, condition):
    """Project a captured geometry-CASE record onto the `retained` input: the SQL, and either the
    ordered `id`/EWKT rows (the capture's text, NULL as `\\N`) or the capture's error."""
    original = RETAINED_ROWS.format(
        columns=f"ST_AsEWKT(CASE WHEN {condition} THEN ST_Buffer(g,1,'unknown=8') ELSE g END) AS ewkt", where="")
    if record["sql"] != original:
        raise ValueError("retained CASE projection SQL/input premise changed")
    projected = (
        f"SELECT i AS id, ST_AsEWKT(CASE WHEN {condition} THEN ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') "
        "ELSE ST_GeomFromWKB(g) END) AS ewkt FROM retained ORDER BY i\n"
    ).encode()
    error = _retained_error(record)
    if error:
        return projected, None, error
    rows = _retained_json_rows(record, {"id", "ewkt"}, [1, 2, 3])
    if any(not isinstance(row["ewkt"], (str, type(None))) for row in rows):
        raise ValueError("retained CASE projection row schema changed")
    return projected, "".join(f"{row['id']}\t{_retained_cell(row['ewkt'])}\n" for row in rows).encode(), None


def retained_buffer_projection(record):
    """Project a captured Buffer-style record onto the retained inputs: (SQL, expected TSV or None,
    the manifest's other case fields). A row's first cell is the id of the input row the projection
    reads, which the capture's own id column names where it has one. The expected cells are the
    capture's: a Buffer cell is its EWKB, so the live test compares a nonempty one by the BUFFER
    tolerance; EMPTY, NULL, SRID, Boolean, text and error cells are exact."""
    name = record["name"]
    buffer = None
    if name in RETAINED_MIXED:
        style, shape, where = RETAINED_MIXED[name]
        theirs, ours, kinds = RETAINED_COLUMNS[shape]
        call = f"ST_Buffer({{g}},1,'{style}')"
        if record["sql"] != RETAINED_ROWS.format(columns=theirs.format(c=call.format(g="g")), where=where):
            raise ValueError("retained projection SQL/input premise changed")
        sql = (f"SELECT i AS id, {ours.format(c=call.format(g='ST_GeomFromWKB(g)'))} FROM retained{where}"
               " ORDER BY i\n")
        table, buffer = "retained", 1 if shape == "ewkb" else None
        keys = {"id", "value"} if shape == "bool" else {"id", "ewkt", "ewkb"} if shape == "ewkb" else {"id", "ewkt"}
        error = _retained_error(record)
        rows = None if error else _retained_json_rows(record, keys, [] if where == " WHERE i=0" else [1, 2, 3])
        if rows is not None:
            if shape == "bool" and any(type(row["value"]) is not bool for row in rows):
                raise ValueError("retained projection row schema changed")
            rows = [(row["id"], [str(row["value"]).lower() if shape == "bool" else row[shape]]) for row in rows]
    elif name in RETAINED_CONSTANT:
        style, shape = RETAINED_CONSTANT[name]
        if record["sql"] != RETAINED_CONSTANT_SQL[shape].format(style=style):
            raise ValueError("retained projection SQL/input premise changed")
        call = f"ST_Buffer(ST_GeomFromWKB(g),1,'{style}')"
        sql = (f"SELECT i AS id, {call if shape == 'ewkb' else f'ST_AsEWKT({call})'} AS {shape} "
               "FROM retained WHERE i=1 ORDER BY i\n")
        table, kinds, buffer = "retained", "it", 1 if shape == "ewkb" else None
        error = _retained_error(record)
        rows = None if error else [(1, row) for row in _retained_psql_rows(record, shape, 1, ids=False)]
    elif name in RETAINED_SCHEMA:
        original, sql, kinds, table, ids, buffer, header = RETAINED_SCHEMA[name]
        if record["sql"] != original:
            raise ValueError("retained projection SQL/input premise changed")
        sql += "\n"
        error = _retained_error(record)
        rows = None if error else list(zip(ids, _retained_psql_rows(record, header, len(ids))))
    else:
        grid = RETAINED_GRID.fullmatch(record["sql"])
        if grid is None or grid["g"] not in RETAINED_GEOMETRY:
            raise ValueError("retained projection SQL/input premise changed")
        table, row = RETAINED_GEOMETRY[grid["g"]]
        sql = (f"SELECT i AS id, ST_Buffer({RETAINED_SOURCE[table]},{grid['d']}{grid['style'] or ''}) AS ewkb "
               f"FROM {table} WHERE i={row} ORDER BY i\n")
        kinds, buffer = "it", 1
        error = _retained_error(record)
        rows = None
        if not error:
            (capture,) = _retained_json_rows(record, {"id", "ewkt", "ewkb"}, [1])
            if (capture["ewkt"] is None) != (capture["ewkb"] is None):
                raise ValueError("retained projection row schema changed")
            rows = [(row, [capture["ewkb"]])]
    fields = {"kinds": kinds, "input": table, "error": error}
    if buffer is not None and not error:
        fields["buffer"] = {"column": buffer, "distance": 1.0}
    tsv = None if rows is None else "".join(
        "\t".join([str(source), *map(_retained_cell, cells)]) + "\n" for source, cells in rows).encode()
    return sql.encode(), tsv, fields


def retained_case_names() -> list[str]:
    """The projected records' names, in capture order."""
    held = {name for names in RETAINED_HOLDS.values() for name in names}
    return [item["original"]["name"] for item in retained_records() if item["original"]["name"] not in held]


def retained_sources() -> dict:
    """The WKB hex of each input row by table and id, which the live test's Buffer comparison reads
    for the scale of a row's tolerance."""
    return {table: {str(row): None if value is None else value.hex() for row, value in rows}
            for table, rows in RETAINED_INPUTS.items()}


def retained_tables() -> dict[str, pa.Table]:
    """The Parquet inputs of the projections."""
    return {f"{name}.parquet": pa.table({"i": pa.array([row for row, _ in RETAINED_INPUTS[name]], pa.int32()),
                                         "g": pa.array([value for _, value in RETAINED_INPUTS[name]], pa.binary())})
            for name in RETAINED_FILES}


def retained_fixture():
    """Check the capture files and the projections derived from them against the manifest
    (tools/oracle_manifest.py), reading files only."""
    from geometry_makevalid_oracle import decode
    manifest_cases.check(RETAINED / "manifest.json", manifest_sets()[RETAINED])
    files, cases, holds = {}, [], []
    reasons = {name: reason for reason, names in RETAINED_HOLDS.items() for name in names}
    for item in retained_records():
        record = item["original"]
        name = record["name"]
        if name in reasons:
            holds.append({"name": name, **item, "capability": reasons[name]})
            continue
        if name in RETAINED_PREDICATES:
            files[f"{name}.sql"], files[f"{name}.tsv"] = retained_projection(record, RETAINED_PREDICATES[name])
            case = {"kinds": "ib", "error": None}
        elif name in RETAINED_CASE_CONDITIONS:
            files[f"{name}.sql"], tsv, error = retained_case_projection(record, RETAINED_CASE_CONDITIONS[name])
            if tsv is not None:
                files[f"{name}.tsv"] = tsv
            case = {"kinds": "it", "error": error}
        else:
            files[f"{name}.sql"], tsv, case = retained_buffer_projection(record)
            if tsv is not None:
                files[f"{name}.tsv"] = tsv
        cases.append({"name": name, "ordered": True, "refusal": None, **case, **item})
    if [case["name"] for case in cases] != retained_case_names():
        raise ValueError("missing or duplicate retained projection")
    points = [decode(wkb.point((0, 0)).hex()), decode(wkb.point(wkb.EMPTY_POINT).hex())]
    for point in points:
        point[2] = 4326
    native_input = {"rows": list(zip([1, 2, 3], [*points, None])), "metadata": {
        "ARROW:extension:name": "geoarrow.point",
        "ARROW:extension:metadata": json.dumps({"crs": "4326", "crs_type": "srid"})}}
    fields = json.loads(json.dumps({"generator": "tools/geometry_functions_file_fixture.py", "cases": cases,
                                    "holds": holds, "input": native_input, "sources": retained_sources()}))
    tables = retained_tables()
    oracle_manifest.check(RETAINED, json.loads((RETAINED / "manifest.json").read_text()),
                          names=[*files, *tables, *RETAINED_CAPTURES], rendered=files, tables=tables,
                          fields=fields, capture=retained_capture_sql)
    print(f"{len(cases)} retained projections; {len(holds)} capability holds (not compared)")


def grading_fixture() -> None:
    """Regenerate comparison metadata from sealed, unchanged independent answers."""
    path = FIXTURE / "manifest.json"
    manifest = json.loads(path.read_text())
    oracle_manifest.check(FIXTURE, manifest, names=_stored_names(), rendered=_sql_files(),
                          capture=lambda: capture_sql(manifest["case_verdicts"]))
    cases, _ = _static_records()
    if [c["name"] for c in manifest["cases"]] != [c["name"] for c in cases]:
        raise SystemExit("grading requires the same retained cases")
    for stored, current in zip(manifest["cases"], cases):
        if any(stored[k] != current[k] for k in ("ordered", "refusal")) or \
                len(stored["kinds"]) != len(current["kinds"]):
            raise SystemExit("grading requires unchanged result schemas and ordering")
        stored["kinds"] = current["kinds"]
    path.write_bytes(oracle_manifest.seal(FIXTURE, manifest, _stored_names(),
                                         capture=capture_sql(manifest["case_verdicts"])))
    check_fixture()


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and their manifest list names, in corpus order."""
    return {FIXTURE: {"cases": list(CASES), "case_verdicts": list(CASE_VERDICTS)},
            RETAINED: {"cases": retained_case_names(), "holds": [
                item["original"]["name"] for item in retained_records()
                if item["original"]["name"] not in retained_case_names()]},
            EAGER_FILES: {"inputs": [*eager_vector_inputs(), *eager_file_tables()]}}


def check_fixture() -> None:
    manifest_cases.check(FIXTURE / "manifest.json", manifest_sets()[FIXTURE])
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    oracle_manifest.check(FIXTURE, manifest, names=_stored_names(), rendered=_sql_files(),
                          capture=lambda: capture_sql(manifest["case_verdicts"]))
    cases, verdicts = _static_records()
    if set(oracle_manifest.fields_of(manifest)) != {"generator", "cases", "case_verdicts"} or \
            manifest["generator"] != "tools/geometry_functions_file_fixture.py" or \
            [{key: value for key, value in case.items() if key not in ("error", "reference_defects")}
             for case in manifest["cases"]] != cases or \
            [{key: verdict[key] for key in ("name", "columns", "expression")} for verdict in manifest["case_verdicts"]] != verdicts or \
            [case["error"] is None for case in manifest["cases"]] != [spec[3] is None for spec in CASES.values()]:
        raise SystemExit("manifest.json case or verdict records differ from the generator")
    for stored, (name, (_, _, _, error, _, *rows)) in zip(manifest["cases"], CASES.items()):
        if error is None:
            if ((FIXTURE / f"{name}.tsv").read_bytes() == b"") != (rows == ["none"]):
                raise SystemExit(f"{name}.tsv: the stored row count differs from the case's")
        elif {"name": name, **stored["error"]} != generate.error_case(name, stored["error"]["postgresql"], *error):
            raise SystemExit(f"{name}: the stored error differs from the case's code, SQLSTATE or divergence")
    lengths = (FIXTURE / "path-lengths.tsv").read_text()
    if _length_defects(lengths)[0] != lengths:
        raise SystemExit("path-lengths.tsv: an infinite length where the exact length is finite")
    for name, table in FILES.items():
        oracle_manifest.check_table(name, pq.read_table(FIXTURE / name), table())
    print(f"{FIXTURE} matches its stored reference answers ({len(CASES)} cases)")


EAGER = ROOT / "tests/fixtures/eager-query.json"
EAGER_FILES = ROOT / "tests/fixtures/eager-files"


def _eager_geometry(value) -> str:
    return "NULL::geometry" if value is None else f"ST_GeomFromWKB(decode('{value.hex()}','hex'))"


def _eager_sql(rows, scalar, *, extended=False) -> str:
    writer = "ST_AsEWKB" if extended else "ST_AsBinary"
    values = ",".join(f"({i},{r['label']},{r['payload']},{generate.sql_literal(r['name'])},"
                      f"{_eager_geometry(r['sample'])},{_eager_geometry(r['footprint'])})" for i, r in enumerate(rows))
    geom = _eager_geometry(scalar)
    return (f"SELECT i,label,payload,name,encode({writer}(sample),'hex') AS sample,"
            f"encode({writer}(footprint),'hex') AS footprint,"
            "encode(float8send(ST_Area(sample)),'hex') AS sample_area,"
            "encode(float8send(ST_Area(footprint)),'hex') AS footprint_area,"
            f"ST_Intersects(sample,{geom}) AS sample_intersects,"
            f"ST_Intersects({geom},sample) AS sample_reflected,"
            f"ST_Intersects(footprint,{geom}) AS footprint_intersects,"
            f"ST_Intersects({geom},footprint) AS footprint_reflected,"
            f"ST_Within(sample,{geom}) AS sample_within,"
            f"ST_Within(footprint,{geom}) AS footprint_within,"
            f"ST_Distance(sample,{geom}) AS sample_distance,"
            f"ST_Distance(footprint,{geom}) AS footprint_distance,"
            f"ST_Contains(sample,{geom}) AS sample_contains,"
            f"ST_Contains(footprint,{geom}) AS footprint_contains,"
            f"ST_Contains({geom},sample) AS sample_contains_reflected,"
            f"ST_Contains({geom},footprint) AS footprint_contains_reflected,"
            f"ST_Covers(sample,{geom}) AS sample_covers,"
            f"ST_Covers(footprint,{geom}) AS footprint_covers,"
            f"ST_Covers({geom},sample) AS sample_covers_reflected,"
            f"ST_Covers({geom},footprint) AS footprint_covers_reflected,"
            f"ST_Touches(sample,{geom}) AS sample_touches,"
            f"ST_Touches(footprint,{geom}) AS footprint_touches,"
            f"ST_Disjoint(sample,{geom}) AS sample_disjoint,"
            f"ST_Disjoint(footprint,{geom}) AS footprint_disjoint,"
            f"ST_CoveredBy(sample,{geom}) AS sample_covered_by,"
            f"ST_CoveredBy(footprint,{geom}) AS footprint_covered_by "
            f"FROM (VALUES {values}) v(i,label,payload,name,sample,footprint) ORDER BY i")


def _eager_inputs():
    sys.path.insert(0, str(ROOT / "tests"))
    from geometry_maps import oracle

    rows = oracle.corpus()
    return (("cases", rows, False), ("polygonal_cases", oracle.polygonal_corpus(), True),
            ("boundary_cases", oracle.boundary_corpus(), False)), oracle.eager_scalars(rows)


def _eager_measure_inputs():
    sys.path.insert(0, str(ROOT / "tests"))
    from geometry_maps import oracle

    return {"points": oracle.measure_corpus(), "polygonal": oracle.measure_corpus(polygonal=True)}


def _eager_measure_sql(rows):
    values = ",".join(f"({i},{r['label']},{r['payload']},{generate.sql_literal(r['name'])},"
                      f"{_eager_geometry(r['sample'])},{_eager_geometry(r['footprint'])})" for i, r in enumerate(rows))
    fields = ["i", "label", "payload", "name"]
    for name in ("sample", "footprint"):
        fields.append(f"encode(ST_AsEWKB({name}),'hex') AS {name}")
    for name in ("sample", "footprint"):
        for label, operation in (("minx", "ST_XMin"), ("miny", "ST_YMin"),
                                 ("maxx", "ST_XMax"), ("maxy", "ST_YMax")):
            fields.append(f"encode(float8send({operation}({name}::box3d)),'hex') AS {name}_{label}")
    for name in ("sample", "footprint"):
        fields.append(f"encode(float8send(ST_Perimeter({name})),'hex') AS {name}_perimeter")
    for name in ("sample", "footprint"):
        fields.append(f"encode(ST_AsEWKB(ST_Centroid({name})),'hex') AS {name}_centroid")
    return ("SELECT " + ",".join(fields) +
            f" FROM (VALUES {values}) v(i,label,payload,name,sample,footprint) ORDER BY i")


def _eager_envelope_inputs():
    sys.path.insert(0, str(ROOT / 'tests'))
    from geometry_maps import oracle

    return oracle.envelope_inputs()


def _eager_envelope_input_records():
    return {group: [{key: value.hex() if isinstance(value, bytes) else value for key, value in row.items()}
                    for row in rows] for group, rows in _eager_envelope_inputs().items()}


def _eager_envelope_queries():
    for group, rows in _eager_envelope_inputs().items():
        for srid in (0, 4326, 3857):
            values = ','.join(f"({i},ST_SetSRID({_eager_geometry(r['sample'])},{srid}),"
                              f"ST_SetSRID({_eager_geometry(r['footprint'])},{srid}))"
                              for i, r in enumerate(rows))
            fields = ['i']
            for name in ('sample', 'footprint'):
                fields += [f"encode(ST_AsEWKB({name}),'hex') AS {name}",
                           f"encode(ST_AsEWKB(ST_Envelope({name})),'hex') AS {name}_envelope",
                           f"encode(float8send(ST_Length(ST_Envelope({name}))+"
                           f"ST_Perimeter(ST_Envelope({name}))),'hex') AS {name}_length"]
            yield group, str(srid), ('SELECT ' + ','.join(fields) +
                  f' FROM (VALUES {values}) v(i,sample,footprint) ORDER BY i')


def _eager_envelope_selections(rows):
    from geometry_makevalid_oracle import decode
    from wkb_collection_reader import empty

    selections = [list(range(len(rows))), [2, 0, 2], []]
    for name in ('sample', 'footprint'):
        for missing in (True, False):
            positions = [i for i, row in enumerate(rows) if
                         (row[name] is None if missing else row[name] is not None and empty(decode(row[name].hex())))]
            if positions:
                selected = [positions[0], positions[0]] if missing else positions
                if selected not in selections:
                    selections.append(selected)
    return selections


def eager_capture_sql() -> str:
    """The recorded eager capture SQL: one query per scalar, then one per measure corpus."""
    groups, scalars = _eager_inputs()
    return ("".join(_eager_sql(rows, scalar, extended=extended) + "\n"
                    for _, rows, extended in groups for scalar in scalars)
            + "".join(_eager_measure_sql(rows) + "\n" for rows in _eager_measure_inputs().values()))


def eager_fixture():
    """Check tests/fixtures/eager-query.json, reading files only: the reference identity, the
    capture SQL, the recorded fields (tools/oracle_manifest.py) and one case per scalar.

    Finite distance tolerance is 8 eps x max(1, largest absolute input
    coordinate, abs(expected distance)); NULL/EMPTY masks and predicates are exact.
    """
    groups, scalars = _eager_inputs()
    manifest = json.loads(EAGER.read_bytes())
    oracle_manifest.check(EAGER.parent, manifest, names=(), unrecorded=None, capture=eager_capture_sql)
    if (manifest["generator"] != "tools/geometry_functions_file_fixture.py"
            or any([case["scalar"] for case in manifest.get(key, [])] != [scalar.hex() for scalar in scalars]
                   or any(len(case["rows"]) != len(rows) for case in manifest.get(key, []))
                   for key, rows, _ in groups)):
        raise ValueError("eager-query.json cases differ from the generator's scalars")
    if set(manifest.get("measures", {})) != set(_eager_measure_inputs()) or any(
            len(manifest["measures"][name]["rows"]) != len(rows)
            for name, rows in _eager_measure_inputs().items()):
        raise ValueError("eager measure records differ from their authored inputs")
    print(f"{EAGER}: matches its stored reference answers ({len(scalars)} scalars)")



EAGER_ENVELOPE = ROOT / 'tests/fixtures/eager-envelope.json'


def eager_envelope_capture_sql():
    return ''.join(sql + '\n' for _, _, sql in _eager_envelope_queries())


def eager_envelope_fixture():
    """Verify sealed Envelope answers and authored SQL/input rendering offline."""
    result = json.loads(EAGER_ENVELOPE.read_bytes())
    oracle_manifest.check(EAGER_ENVELOPE.parent, result, names=(), unrecorded=None,
                          capture=eager_envelope_capture_sql)
    groups = _eager_envelope_inputs()
    inputs = _eager_envelope_input_records()
    if result['inputs'] != inputs:
        raise ValueError('Envelope authored inputs differ')
    if set(result['geometry']) != set(groups):
        raise ValueError('Envelope group inventory differs')
    from geometry_makevalid_oracle import decode

    def labelled(tree, srid):
        if tree is not None:
            tree[2] = srid
            if tree[0] >= 4:
                for child in tree[3]:
                    labelled(child, srid)
        return tree

    for group, rows in groups.items():
        if set(result['geometry'][group]) != {'0', '4326', '3857'}:
            raise ValueError('Envelope SRID inventory differs')
        for srid, record in result['geometry'][group].items():
            if (not record['rows'] or len(record['rows']) != len(rows)
                    or [row[0] for row in record['rows']] != [str(i) for i in range(len(rows))]):
                raise ValueError('incomplete or reordered Envelope geometry oracle')
            columns = [column['name'] for column in record['columns']]
            for row, source in zip(record['rows'], rows):
                for name in ('sample', 'footprint'):
                    authored = source[name]
                    if decode(row[columns.index(name)]) != labelled(
                            decode(None if authored is None else authored.hex()), int(srid)):
                        raise ValueError('Envelope captured source differs from authored input')
    containers = result['containers']
    if containers['reference'] != {'geopandas': '1.1.4', 'pandas': '3.0.3', 'shapely': '2.1.2'}:
        raise ValueError('unrecognized Envelope container oracle')
    inventory = [(group, strings, positions) for strings in (False, True)
                 for group, rows in groups.items() for positions in _eager_envelope_selections(rows)]
    if [(c['group'], c['strings'], c['positions']) for c in containers['cases']] != inventory:
        raise ValueError('Envelope container inventory differs')
    print(f'{EAGER_ENVELOPE}: matches stored reference answers')
    return result


def eager_file_tables():
    """Deterministic file inputs from the independently authored eager corpus."""
    sys.path.insert(0, str(ROOT / "tests"))
    from geometry_maps import oracle

    rows = oracle.polygonal_corpus()
    table = pa.table({name: pa.array([row[name] for row in rows],
        type=pa.large_binary() if name in ("sample", "footprint") else None)
        for name in ("payload", "sample", "name", "footprint")})
    declarations = {name: {"encoding": "WKB", "geometry_types": ["Polygon", "MultiPolygon"],
        "crs": {"id": {"authority": "EPSG", "code": 3857 if name == "sample" else 4326}}}
        for name in ("sample", "footprint")}
    def metadata(value, *, primary="sample", declared=None):
        geo = {"version": "1.1.0", "columns": declarations if declared is None else declared}
        if primary is not None:
            geo["primary_column"] = primary
        return value.replace_schema_metadata({b"geo": json.dumps(geo, sort_keys=True).encode()})
    outputs = {"polygonal.parquet": metadata(table), "ambiguous.parquet": metadata(table, primary=None),
        "zero.parquet": metadata(table.slice(0, 0)),
        "no-attributes.parquet": metadata(table.select(["sample", "footprint"])),
        "raw.parquet": table}
    outputs["projection.parquet"] = metadata(table.append_column("unsupported", pa.array(
        [[1, 2]] * len(rows), type=pa.list_(pa.field("element", pa.int64())))))
    outputs["spherical.parquet"] = metadata(table, declared={name: {**value, "edges": "spherical"}
                                                          for name, value in declarations.items()})
    outputs["bad-primary.parquet"] = metadata(table, primary="absent")
    all_null = table
    for name in ("sample", "footprint"):
        all_null = all_null.set_column(all_null.schema.get_field_index(name), name,
                                      pa.nulls(len(rows), type=pa.large_binary()))
    outputs["all-null.parquet"] = metadata(all_null)
    source = ROOT / "tests/fixtures/filegdb/ordinary.rows.json"
    captured = next(layer for layer in json.loads(source.read_bytes()) if layer["name"] == "Points")
    full_crs = json.loads(captured["schema"]["arrow_metadata"]["SHAPE"]["ARROW:extension:metadata"])["crs"]
    opaque_crs = {key: value for key, value in full_crs.items() if key != "id"}
    for name, crs in (("full-crs", full_crs), ("unknown-crs", None), ("opaque-crs", opaque_crs)):
        outputs[name + ".parquet"] = metadata(table.select(["sample"]), declared={
            "sample": {"encoding": "WKB", "geometry_types": ["Polygon", "MultiPolygon"], "crs": crs}})
    outputs["default-crs.parquet"] = metadata(table.select(["sample"]), declared={
        "sample": {"encoding": "WKB", "geometry_types": ["Polygon", "MultiPolygon"]}})
    outputs["secondary-default-crs.parquet"] = metadata(table, declared={
        "sample": declarations["sample"],
        "footprint": {"encoding": "WKB", "geometry_types": ["Polygon", "MultiPolygon"]}})
    points = eager_vector_inputs()
    point_rows = json.loads(points["points.json"])
    coordinates = [None if row["geometry"] is None else
                   {"x": row["geometry"]["coordinates"][0], "y": row["geometry"]["coordinates"][1]}
                   if row["geometry"]["coordinates"] else {"x": float("nan"), "y": float("nan")}
                   for row in point_rows]
    point_type = pa.struct([pa.field("x", pa.float64(), nullable=False), pa.field("y", pa.float64(), nullable=False)])
    outputs["native-point.parquet"] = metadata(pa.table({"payload": [row["id"] for row in point_rows],
        "geometry": pa.array(coordinates, type=point_type)}), primary="geometry", declared={
        "geometry": {"encoding": "point", "geometry_types": ["Point"], "crs": full_crs}})
    outputs["line.parquet"] = pa.table({"shape": pa.array([
        wkb.line([(0, 0), (1, 1)])], type=pa.large_binary())})

    outputs["unsupported-z.parquet"] = pa.table({"shape": pa.array([
        wkb.point((1, 2), dim="z", rest=[3])], type=pa.large_binary())})
    outputs["invalid-wkb.parquet"] = pa.table({"shape": pa.array([b"\x01"], type=pa.large_binary())})
    return outputs


def eager_vector_inputs():
    """Point, EMPTY, NULL and duplicate inputs from the pinned independent capture."""
    import csv
    import io

    source = ROOT / "backends/cuda/tests/geometry/fixtures/empty-members-oracle.tsv"
    with source.open() as stream:
        captured = {row["case"]: row for row in csv.DictReader(stream, delimiter="\t")}
    rows = [captured["point"], captured["point-empty"], None, captured["point"]]
    records = [{"id": [7, 3, 7, 7][i], "name": None if row is None else row["case"],
                "wkt": None if row is None else row["wkt"],
                "wkb": None if row is None else row["ewkb"],
                "geometry": None if row is None else json.loads(row["geojson"])}
               for i, row in enumerate(rows)]
    features = [{"type": "Feature", "properties": {"payload": row["id"], "name": row["name"]},
                 "geometry": row["geometry"]} for row in records]
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter=";", lineterminator="\n")
    writer.writerow(["payload", "name", "shape"])
    writer.writerows((row["id"], row["name"], row["wkt"]) for row in records)
    return {"points.csv": stream.getvalue().encode(),
            "points.geojson": json.dumps({"type": "FeatureCollection", "features": features}).encode(),
            "points.geojsonl": ("\n".join(map(json.dumps, features)) + "\n").encode(),
            "points.json": (json.dumps(records, sort_keys=True) + "\n").encode()}


def eager_files_fixture(check=False):
    directory = EAGER_FILES
    inputs = ["tests/fixtures/eager-query.json", "tests/fixtures/filegdb/ordinary.rows.json",
              "backends/cuda/tests/geometry/fixtures/empty-members-oracle.tsv"]
    rendered = eager_vector_inputs()
    for name, table in eager_file_tables().items():
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression="NONE")
        rendered[name] = sink.getvalue().to_pybytes()
    record = {"generator": "tools/geometry_functions_file_fixture.py",
              "reference": json.loads(EAGER.read_bytes())["reference"],
              "inputs": list(rendered), "input_sha256": oracle_manifest.input_digests(inputs)}
    if check:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        manifest_cases.check(directory / "manifest.json", manifest_sets()[directory])
        oracle_manifest.check(directory, manifest, names=rendered, inputs=inputs, rendered=rendered,
                              capture=eager_capture_sql)
        for key, value in record.items():
            if manifest[key] != value:
                raise ValueError(f"eager file input record differs: {key}")
        for name, table in eager_file_tables().items():
            oracle_manifest.check_table(name, pq.read_table(directory / name), table)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in rendered.items():
            (directory / name).write_bytes(data)
        (directory / "manifest.json").write_bytes(oracle_manifest.seal(
            directory, record, names=rendered, capture=eager_capture_sql()))
    print(f"{directory}: {len(rendered)} independent eager inputs {'checked' if check else 'generated'}")


BUFFER_PRESENTATION = ROOT / "tests/fixtures/eager-buffer.json"


def eager_buffer_native():
    """Unchanged pinned Buffer answers, restricted to eager XY Point/polygonal inputs."""
    import csv
    import sys

    path = ROOT / "backends/cuda/tests/geometry/fixtures/buffer-oracle.tsv"
    manifest = json.loads(path.with_name("buffer-oracle-manifest.json").read_bytes())
    oracle_manifest.check_identity(manifest["reference"])
    if oracle_manifest.digest(path.read_bytes()) != manifest["sha256"][path.name]:
        raise ValueError("Buffer oracle hash mismatch")
    csv.field_size_limit(sys.maxsize)
    rows = list(csv.DictReader(path.read_text().splitlines(), delimiter="\t"))
    names = ("point-quad16", "point-quad2", "point-negative", "point-zero", "point-empty",
             "square-out", "square-in", "square-eroded", "square-zero", "square-quad1",
             "holed-out", "holed-in", "notch-in", "multipolygon-apart")
    selected = [next(row for row in rows if row["name"] == name) for name in names]
    if not selected:
        raise ValueError("empty Buffer oracle")
    return selected


def eager_buffer_inputs():
    rows = {row["name"]: row for row in eager_buffer_native()}
    empty = "010300000000000000"
    return {
        "points": [rows["point-quad16"]["input_wkb"], rows["point-quad2"]["input_wkb"],
                   None, rows["point-empty"]["input_wkb"]],
        "polygonal": [rows["notch-in"]["input_wkb"], rows["holed-in"]["input_wkb"], None, empty],
    }


def eager_buffer_options():
    return [({}, "default"), ({"distance": 0}, "zero"), ({"distance": -1.5}, "negative"),
            ({"distance": "nan"}, "nan"), ({"distance": "inf"}, "infinity"),
            ({"distance": "-inf"}, "negative_infinity"),
            ({"resolution": 1}, "q1"), ({"resolution": 0}, "q0"),
            ({"resolution": -3}, "q_negative"), ({"resolution": 2**31}, "q_overflow"),
            ({"resolution": None}, "q_none"), ({"resolution": 2.5}, "q_float"),
            ({"resolution": "4"}, "q_text"), ({"cap_style": "flat"}, "flat"),
            ({"join_style": "bevel"}, "bevel"), ({"single_sided": True}, "single"),
            ({"cap_style": "bad"}, "bad_cap"), ({"join_style": "bad"}, "bad_join"),
            ({"mitre_limit": None}, "mitre_none"), ({"mitre_limit": 0}, "mitre_zero"),
            ({"mitre_limit": "nan"}, "mitre_nan"), ({"quad_segs": 8}, "alias"),
            ({"distance": None}, "distance_none"), ({"distance": "1"}, "distance_text"),
            ({"distance": True, "cap_style": 1, "join_style": 1}, "numeric_styles"),
            ({"distance": False}, "false"),
            ({"distance": {"numpy": "int64", "value": 0}}, "numpy_int_zero"),
            ({"distance": {"numpy": "float32", "value": 0}}, "numpy_float32_zero"),
            ({"distance": {"numpy": "float64", "value": 0}}, "numpy_float64_zero"),
            ({"distance": 0, "resolution": 65537}, "q_large"),
            ({"distance": 0, "resolution": {"numpy": "int64", "value": 2**31}}, "q_numpy_overflow")]


def eager_buffer_arguments(raw):
    import numpy as np

    def operand(value):
        if isinstance(value, dict):
            if "array" in value:
                return np.array(value["array"])
            if "object" in value:
                return object()
            if "float" in value:
                return float(value["float"])
            return getattr(np, value["numpy"])(value["value"])
        return float(value) if value in ("nan", "inf", "-inf") else value
    return {key: operand(value) for key, value in raw.items()}


def _eager_buffer_identity(value):
    problems = oracle_manifest._identity(value)
    if problems:
        raise ValueError(problems)
    if tuple(value.get(key) for key in ("geopandas", "pandas", "shapely", "geos")) != (
            "1.1.4", "3.0.3", "2.1.2", "3.13.1"):
        raise ValueError("buffer presentation reference drift")


def eager_buffer_fixture():
    """Verify stored Buffer presentation, source identities and complete case inventory.

    Read tests/fixtures/eager-buffer.json without a reference runtime. Geometry
    authority remains the unchanged pinned SDK Buffer captures.
    """
    inputs = eager_buffer_inputs()
    options = eager_buffer_options()
    source = "backends/cuda/tests/geometry/fixtures/buffer-oracle.tsv"
    record = json.loads(BUFFER_PRESENTATION.read_bytes())
    oracle_manifest.check(BUFFER_PRESENTATION.parent, record, names=(), inputs=[source],
                          unrecorded=None, identity=_eager_buffer_identity)
    if record["inputs"] != inputs or record["options"] != [[a, b] for a, b in options]:
        raise ValueError("buffer presentation inputs differ")
    expected = [(profile, selection, crs, name) for profile in inputs
                for selection in ("all", "missing", "empty", "zero")
                for crs in (None, 3857, 4326) for _, name in options]
    if [(r["profile"], r["selection"], r["crs"], r["option"]) for r in record["cases"]] != expected:
        raise ValueError("incomplete buffer presentation oracle")
    return record


def eager_buffer_argument_fixture():
    """Read sealed external Buffer argument observations without a reference runtime."""
    original = eager_buffer_fixture()
    path = ROOT / "tests/fixtures/eager-buffer-arguments.json"
    record = json.loads(path.read_bytes())
    oracle_manifest.check(path.parent, record, names=(), inputs=["tests/fixtures/eager-buffer.json"],
                          unrecorded=None, identity=_eager_buffer_identity)
    points = original["inputs"]["points"]
    if record["inputs"] != [points[0], None, points[3]]:
        raise ValueError("buffer argument source differs")
    names = [name for name, _ in record["options"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("empty or repeated buffer argument options")
    expected = [(name, crs, selection) for crs in (None, 4326) for selection in ("all", "zero") for name in names]
    if [(case["option"], case["crs"], case["selection"]) for case in record["cases"]] != expected:
        raise ValueError("incomplete buffer argument oracle")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check", "grading", "retained-check", "eager-check", "eager-files-generate", "eager-files-check", "eager-buffer-check", "eager-envelope-check"])
    args = parser.parse_args()
    if args.command == "grading":
        grading_fixture()
    elif args.command == "eager-envelope-check":
        eager_envelope_fixture()
    elif args.command == "eager-buffer-check":
        eager_buffer_fixture()
        eager_buffer_argument_fixture()
    elif args.command.startswith("eager-files-"):
        eager_files_fixture(check=args.command == "eager-files-check")
    elif args.command == "eager-check":
        eager_fixture()
    elif args.command == "retained-check":
        retained_fixture()
    else:
        check_fixture()


if __name__ == "__main__":
    main()
