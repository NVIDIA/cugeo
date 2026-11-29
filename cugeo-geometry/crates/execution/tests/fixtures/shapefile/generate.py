#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check the Shapefile + DBF fixtures of IO port item 8.

The writer follows the ESRI Shapefile whitepaper (1998) and the dBASE III
table layout byte for byte, with no third-party dependency. ``expected.json``
is the oracle: per record its geometry as ISO WKT under ESRI polygon semantics
(clockwise rings are exteriors, each counterclockwise hole belongs to the
smallest exterior containing it, an uncontained hole is promoted to an
exterior; one exterior is a Polygon, several a MultiPolygon), its typed
attributes and its DBF deletion flag.

``regions`` record 0 is the multi-exterior regression: two clockwise
exteriors, the first with a hole. Decoding every Polygon record as one Polygon
whose first ring is the exterior gives POLYGON ((A), (hole), (B)) -- the second
exterior becomes a hole. The oracle is MULTIPOLYGON (((A), (hole)), ((B))).

``--check-gdal`` cross-checks the geometry and attribute oracle against GDAL
(``ogr2ogr -f CSV``) when it is installed; GDAL skips deleted records.

    uv run python crates/execution/tests/fixtures/shapefile/generate.py [--check-gdal]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import decimal
import io
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

NULL, POINT, POLYLINE, POLYGON, MULTIPOINT = 0, 1, 3, 5, 8
Z_TYPES = {11, 13, 15, 18}
M_TYPES = {21, 23, 25, 28}


def base_of(shape_type: int) -> int:
    return {0: 0, 1: 1, 11: 1, 21: 1, 3: 3, 13: 3, 23: 3, 5: 5, 15: 5, 25: 5, 8: 8, 18: 8, 28: 8}[shape_type]


def c(x: float, y: float) -> tuple[float, float, float, float]:
    return (float(x), float(y), 10.0 * x + y, 1000.0 + x)


def cw_square(x: float, y: float, s: float):
    return [c(x, y), c(x, y + s), c(x + s, y + s), c(x + s, y), c(x, y)]


def ccw_square(x: float, y: float, s: float):
    return [c(x, y), c(x + s, y), c(x + s, y + s), c(x, y + s), c(x, y)]


def line(*points):
    return [c(x, y) for x, y in points]


# ---- Shapefile writer ------------------------------------------------------


def record_content(file_type: int, record) -> bytes:
    """record = (type, parts, write_m) with parts a list of coordinate lists."""
    rtype, parts, write_m = record
    if rtype == NULL:
        return struct.pack("<i", 0)
    base, z = base_of(file_type), file_type in Z_TYPES
    m = (z or file_type in M_TYPES) and write_m
    points = [p for part in parts for p in part]
    out = bytearray(struct.pack("<i", rtype))
    if base == POINT:
        x, y, zz, mm = points[0]
        out += struct.pack("<2d", x, y)
        if z:
            out += struct.pack("<d", zz)
        if file_type in M_TYPES or (z and write_m):
            out += struct.pack("<d", mm)
        return bytes(out)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    out += struct.pack("<4d", min(xs, default=0), min(ys, default=0), max(xs, default=0), max(ys, default=0))
    if base != MULTIPOINT:
        out += struct.pack("<i", len(parts))
    out += struct.pack("<i", len(points))
    if base != MULTIPOINT:
        start = 0
        for part in parts:
            out += struct.pack("<i", start)
            start += len(part)
    for p in points:
        out += struct.pack("<2d", p[0], p[1])
    if not points:
        return bytes(out)
    for k, present in ((2, z), (3, m)):
        if present:
            values = [p[k] for p in points]
            out += struct.pack("<2d", min(values), max(values))
            out += struct.pack(f"<{len(values)}d", *values)
    return bytes(out)


def shp_header(file_type: int, file_bytes: int) -> bytes:
    return struct.pack(">7i", 9994, 0, 0, 0, 0, 0, file_bytes // 2) + struct.pack("<2i", 1000, file_type) + bytes(64)


def write_shapefile(stem: Path, file_type: int, records) -> None:
    bodies = [record_content(file_type, r) for r in records]
    shp = bytearray()
    shx = bytearray()
    offset = 100
    for number, body in enumerate(bodies, start=1):
        shx += struct.pack(">2i", offset // 2, len(body) // 2)
        shp += struct.pack(">2i", number, len(body) // 2) + body
        offset += 8 + len(body)
    stem.with_suffix(".shp").write_bytes(shp_header(file_type, 100 + len(shp)) + shp)
    stem.with_suffix(".shx").write_bytes(shp_header(file_type, 100 + len(shx)) + shx)


# ---- DBF writer ------------------------------------------------------------


class Raw:
    """Exact field bytes plus the value a conforming reader produces from them
    (None: NULL; ERROR: the reader must reject the row)."""

    def __init__(self, data: bytes, value):
        self.data, self.value = data, value


ERROR = object()


def write_dbf(stem: Path, fields, rows, deleted=(), encoding="utf-8", ldid=0) -> None:
    """fields: (name, type, width, decimals); rows: tuples of Python values."""
    header_length = 32 + 32 * len(fields) + 1
    record_length = 1 + sum(f[2] for f in fields)
    out = bytearray(struct.pack("<B3BIHH", 0x03, 126, 9, 29, len(rows), header_length, record_length))
    out += bytes(17) + bytes([ldid]) + bytes(2)
    for name, ftype, width, decimals in fields:
        out += name.encode("ascii").ljust(11, b"\0") + ftype.encode("ascii") + bytes(4)
        # Character fields wider than 255 keep the width's high byte in the
        # decimal-count byte (Clipper/FoxPro convention).
        low, high = (width & 0xFF, width >> 8) if ftype == "C" else (width, decimals)
        out += struct.pack("<BB", low, high) + bytes(14)
    out += b"\r"
    for i, row in enumerate(rows):
        out += b"*" if i in deleted else b" "
        for (name, ftype, width, decimals), value in zip(fields, row):
            out += encode_value(ftype, width, decimals, value, encoding)
    out += b"\x1a"
    stem.with_suffix(".dbf").write_bytes(out)


def encode_value(ftype: str, width: int, decimals: int, value, encoding: str) -> bytes:
    if isinstance(value, Raw):
        value = value.data
    if isinstance(value, bytes):  # raw field bytes (malformed or special cases)
        assert len(value) <= width, (value, width)
        return value.ljust(width)
    if value is None:
        return b" " * width
    if ftype == "C":
        return value.encode(encoding).ljust(width, b" ")[:width]
    if ftype in "NF":
        text = f"{value:.{decimals}f}" if decimals else str(int(value))
        return text.rjust(width).encode("ascii")
    if ftype == "D":
        return value.strftime("%Y%m%d").encode("ascii")
    if ftype == "L":
        return (b"T" if value else b"F")
    raise ValueError(ftype)


# ---- Oracle ----------------------------------------------------------------


def shoelace(ring) -> float:
    return 0.5 * sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1] for i in range(len(ring) - 1))


def locate(ring, x, y) -> int:
    """-1 boundary, 0 outside, 1 inside."""
    inside = False
    for (ax, ay, *_), (bx, by, *_) in zip(ring, ring[1:]):
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if cross == 0 and min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by):
            return -1
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return 1 if inside else 0


def contains(outer, inner) -> bool:
    ob = (min(p[0] for p in outer), min(p[1] for p in outer), max(p[0] for p in outer), max(p[1] for p in outer))
    ib = (min(p[0] for p in inner), min(p[1] for p in inner), max(p[0] for p in inner), max(p[1] for p in inner))
    if not (ob[0] <= ib[0] and ob[1] <= ib[1] and ob[2] >= ib[2] and ob[3] >= ib[3]):
        return False
    for x, y, *_ in inner[:-1]:
        where = locate(outer, x, y)
        if where >= 0:
            return where == 1
    return True


def group_rings(rings):
    areas = [shoelace(r) for r in rings]
    parent = list(range(len(rings)))
    for h, area in enumerate(areas):
        if area <= 0:
            continue
        best = math.inf
        for e, outer in enumerate(rings):
            if e != h and areas[e] <= 0 and -areas[e] < best and contains(outer, rings[h]):
                best, parent[h] = -areas[e], e
    return [[rings[e]] + [rings[h] for h in range(len(rings)) if h != e and parent[h] == e]
            for e in range(len(rings)) if parent[e] == e]


def fmt(v: float) -> str:
    return repr(float(v)).removesuffix(".0") if float(v).is_integer() else repr(float(v))


def wkt(file_type: int, record) -> str | None:
    rtype, parts, write_m = record
    if rtype == NULL:
        return None
    base, z = base_of(file_type), file_type in Z_TYPES
    points = [p for part in parts for p in part]
    m = bool(points) and ((z and write_m) or file_type in M_TYPES and (write_m or base == POINT))
    z = z and bool(points)
    tag = " ZM" if z and m else " Z" if z else " M" if m else ""

    def coord(p):
        values = [p[0], p[1]] + ([p[2]] if z else []) + ([p[3]] if m else [])
        return " ".join(fmt(v) for v in values)

    def seq(ring):
        return "(" + ", ".join(coord(p) for p in ring) + ")"

    if base == POINT:
        return f"POINT{tag} ({coord(points[0])})"
    if base == MULTIPOINT:
        return f"MULTIPOINT{tag} EMPTY" if not points else f"MULTIPOINT{tag} (" + ", ".join(f"({coord(p)})" for p in points) + ")"
    if base == POLYLINE:
        if not parts:
            return f"LINESTRING{tag} EMPTY"
        if len(parts) == 1:
            return f"LINESTRING{tag} " + seq(parts[0])
        return f"MULTILINESTRING{tag} (" + ", ".join(seq(p) for p in parts) + ")"
    if not parts:
        return f"POLYGON{tag} EMPTY"
    polygons = group_rings(parts)
    body = ["(" + ", ".join(seq(r) for r in polygon) + ")" for polygon in polygons]
    return f"POLYGON{tag} " + body[0] if len(body) == 1 else f"MULTIPOLYGON{tag} (" + ", ".join(body) + ")"


# ---- Datasets --------------------------------------------------------------

REGION_FIELDS = [("ID", "N", 18, 0), ("CODE", "N", 9, 0), ("RATIO", "N", 12, 4), ("NAME", "C", 24, 0),
                 ("FLAG", "L", 1, 0), ("DAY", "D", 8, 0), ("WIDE", "N", 20, 0)]


def datasets():
    lake = [cw_square(0, 0, 100), ccw_square(10, 10, 80), cw_square(20, 20, 60), ccw_square(40, 40, 10)]
    regions = [
        (POLYGON, [cw_square(0, 0, 10), ccw_square(2, 2, 2), cw_square(20, 0, 5)], True),
        (NULL, [], True),
        (POLYGON, lake, True),
        (POLYGON, [ccw_square(3, 3, 3)], True),
        (POLYGON, [cw_square(0, 0, 4)], True),
        (POLYGON, [cw_square(200, 0, 10), cw_square(220, 0, 10), ccw_square(201, 1, 2), ccw_square(221, 1, 2)], True),
    ]
    region_rows = [
        (1, 7, 1.5, "zero-ünï", True, dt.date(2024, 1, 31), 12345678901234567890),
        (2, None, None, None, None, None, None),
        (3, -42, -0.0625, "lake", False, dt.date(1999, 12, 31), 1),
        (4, 999999999, 1234567.8912, "Ωmega", True, dt.date(2000, 2, 29), -5),
        (5, -99999999, 0.0, "  lead", False, dt.date(1970, 1, 1), 0),
        (-99999999999999999, 0, 3.25, "tail", True, dt.date(2026, 9, 29), 7),
    ]
    points = [(POINT, [[c(-111.76 + 0.01 * i, 34.87 + 0.005 * (i % 7))]], True) for i in range(40)]
    point_rows = [(i + 1, f"pt{i}-€Š" if i % 5 == 0 else f"pt{i}") for i in range(40)]
    lines = [
        (13, [line((0, 0), (1, 1), (2, 0))], True),
        (13, [line((0, 0), (1, 1)), line((5, 5), (6, 6), (7, 5))], True),
        (NULL, [], True),
        (13, [line((3, 3), (4, 3))], False),
    ]
    line_rows = [(1, "é-ß"), (2, "ÿ"), (3, None), (4, "plain")]
    multipoints = [(28, [[c(1, 2)]], True), (28, [[c(0, 0), c(1, 1), c(2, 0)]], True), (NULL, [], True)]
    return [
        # name, shape type, records, fields, attribute rows, deleted, cpg, encoding, ldid
        ("regions", POLYGON, regions, REGION_FIELDS, region_rows, (), "UTF-8", "utf-8", 0),
        ("srid_points", POINT, [(POINT, [[c(1, 2)]], True), (NULL, [], True),
                               (POINT, [[c(1, 2)]], True)],
         [("ID", "N", 18, 0)], [(1,), (2,), (3,)], (), "UTF-8", "utf-8", 0),
        ("points", POINT, points, [("ID", "N", 18, 0), ("NAME", "C", 16, 0)], point_rows, (), "CP1252", "cp1252", 0),
        ("lines_z", 13, lines, [("ID", "N", 10, 0), ("NAME", "C", 8, 0)], line_rows, (), "LATIN1", "latin-1", 0),
        ("multipoint_m", 28, multipoints, [("ID", "N", 4, 0)], [(1,), (2,), (3,)], (), None, "ascii", 0),
        ("deleted", POINT, points[:5], [("ID", "N", 18, 0), ("NAME", "C", 16, 0)], point_rows[:5], (1, 3), "UTF-8",
         "utf-8", 0),
        ("unknown_cpg", POINT, points[:2], [("NAME", "C", 8, 0)], [("a",), ("b",)], (), "KOI8-R", "ascii", 0),
        ("ldid_latin1", POINT, points[:2], [("NAME", "C", 8, 0)], [("café",), ("b",)], (), None, "latin-1", 0x57),
        ("nocpg_nonascii", POINT, points[:2], [("NAME", "C", 8, 0)], [("ok",), ("café",)], (), None, "latin-1", 0),
        ("bad_numeric", POINT, points[:2], [("ID", "N", 6, 0)], [(1,), (b"  1x2",)], (), None, "ascii", 0),
        ("numbers", POINT, points[:8], NUMBER_FIELDS, number_rows(), (), "UTF-8", "utf-8", 0),
        ("bad_values", POINT, points[:3], BAD_FIELDS, bad_rows(), (), "UTF-8", "utf-8", 0),
        ("bad_cp1252", POINT, points[:2], [("NAME", "C", 4, 0)], [("ok",), (Raw(b"a\x81", ERROR),)], (), "CP1252",
         "cp1252", 0),
        ("exponents", POINT, points[:4], EXPONENT_FIELDS, exponent_rows(), (), "UTF-8", "utf-8", 0),
        ("bad_exponents", POINT, points[:3], BAD_EXPONENT_FIELDS, bad_exponent_rows(), (), "UTF-8", "utf-8", 0),
        ("wide_decimals", POINT, points[:7], WIDE_FIELDS, wide_rows(), (), "UTF-8", "utf-8", 0),
        ("bad_wide_decimals", POINT, points[:3], BAD_WIDE_FIELDS, bad_wide_rows(), (), "UTF-8", "utf-8", 0),
        ("grouping", POLYGON, GROUPING, [("CASE", "C", 16, 0)], [(n,) for n in GROUPING_NAMES], (), "UTF-8",
         "utf-8", 0),
    ]


def ring(*points):
    return [c(x, y) for x, y in points]


# Ring-grouping edges, one Polygon record each. The shapefile_decode_layout
# SDK test pins the same records' grouping literally (grouping()), and
# --check-gdal compares them with GDAL's organizePolygons; see
# GDAL_GEOMETRY_DIFFERENCES for the deliberate departures.
GROUPING_CASES = [
    # Holes touching the exterior along an edge and at a single corner.
    ("touch_edge", [cw_square(0, 0, 10), ccw_square(0, 4, 2), ccw_square(8, 8, 2)]),
    # Two exteriors sharing an edge; the hole lies on the shared edge and
    # inside only the second exterior.
    ("shared_edge", [cw_square(0, 0, 10), cw_square(10, 0, 10), ccw_square(10, 4, 2)]),
    # Nested exteriors: the hole belongs to the smallest containing one.
    ("nested", [cw_square(0, 0, 100), cw_square(10, 10, 80), ccw_square(20, 20, 10)]),
    # Identical exteriors: the tie goes to the first in source order.
    ("tie", [cw_square(0, 0, 10), cw_square(0, 0, 10), ccw_square(2, 2, 2)]),
    # A hole equal to its exterior (every vertex on the boundary).
    ("same_ring", [cw_square(0, 0, 10), ccw_square(0, 0, 10)]),
    # A hole crossing the exterior: its first vertex decides containment.
    ("crossing", [cw_square(0, 0, 10), ccw_square(8, 4, 4)]),
    # Zero-area rings (collinear, and a spike) are exteriors of their own.
    ("zero_area", [cw_square(0, 0, 10), ring((2, 2), (3, 3), (4, 4), (2, 2)),
                   ring((20, 0), (21, 0), (20, 0), (20, 0))]),
    # A hole listed before its exterior, and one after an unrelated island.
    ("order", [ccw_square(1, 1, 2), cw_square(30, 0, 5), cw_square(0, 0, 10), ccw_square(31, 1, 2)]),
]
GROUPING_NAMES = [name for name, _ in GROUPING_CASES]
GROUPING = [(POLYGON, rings, True) for _, rings in GROUPING_CASES]


# Float parsing edges: >2^53 mantissas, 19 significant digits, exponents,
# signed zero, '*' fill; exact decimals with implicit and trailing-zero
# fractions; a 300-byte character field (width high byte in the decimals byte).
NUMBER_FIELDS = [("F", "F", 24, 8), ("DEC", "N", 10, 3), ("SMALL", "N", 4, 0), ("DAY", "D", 8, 0),
                 ("OK", "L", 1, 0), ("LONG", "C", 300, 0)]


def number_rows():
    f = lambda text: Raw(text.encode("ascii"), float(text))  # noqa: E731
    long_text = "x" * 290 + "é-end"
    return [
        (f("1234567890123456789"), 1.5, Raw(b"+007", 7), Raw(b"00000000", None), Raw(b"?", None), long_text),
        (f("0.1"), Raw(b"-.5", -0.5), Raw(b"****", None), dt.date(1900, 1, 1), Raw(b"y", True), "  pad  "),
        (f("-9007199254740993"), Raw(b"12", 12.0), -999, Raw(b"        ", None), Raw(b"N", False),
         Raw(b"nul\0junk", "nul")),
        (f("123456789.0123456789"), Raw(b" 1.50000", 1.5), 0, dt.date(9999, 12, 31), Raw(b" ", None), None),
        (Raw(b"   *******", None), None, None, None, None, "a"),
        (f("2.5e-3"), 0.0, 1, dt.date(1970, 1, 2), True, "b"),
        (f("0.3000000000000000444"), -1.001, -1, dt.date(1969, 12, 31), False, "c"),
        (f("-0"), 99999.999, 9999, dt.date(2024, 2, 29), True, "d"),
    ]


# One malformed value per field, always in row 1 (rows 0 and 2 are valid), so
# projecting a single field isolates each rejection.
BAD_FIELDS = [("BADF", "F", 12, 2), ("BADD", "D", 8, 0), ("BADL", "L", 1, 0), ("BADN", "N", 6, 0),
              ("BADDEC", "N", 8, 2), ("BADU", "C", 4, 0), ("RANGE", "F", 12, 2)]


def bad_rows():
    return [
        (1.5, dt.date(2020, 1, 1), True, 1, 1.25, "ok", 1.0),
        (Raw(b"1.2.3", ERROR), Raw(b"20230230", ERROR), Raw(b"X", ERROR), Raw(b"--1", ERROR),
         Raw(b"1.234", ERROR), Raw(b"\xff", ERROR), Raw(b"1e400", ERROR)),
        (2.5, dt.date(2020, 1, 2), False, 2, 2.5, "ok", 2.0),
    ]


# Exponent notation in N fields (GDAL and ArcGIS write e.g. 1.23456789000e+004
# into N(19,11)): exact at the field's scale, including INT32/INT64 fields.
EXPONENT_FIELDS = [("E19", "N", 19, 11), ("I9", "N", 9, 0), ("I18", "N", 18, 0), ("DEC", "N", 10, 3)]


def exponent_rows():
    n = lambda text: Raw(text.encode("ascii"), float(text))  # noqa: E731
    i = lambda text: Raw(text.encode("ascii"), int(float(text)))  # noqa: E731
    return [
        (n("1.23456789000e+004"), i("1.5e3"), i("1.2345e+10"), n("1e-3")),
        (n("-1.0E0"), i("-12E+1"), i("-5E2"), n("1500e-3")),
        (n("0e5"), i("999999e3"), i("0.000e0"), n("+.25e1")),
        (None, None, None, None),
    ]


# Exponents whose value is not representable at the field's scale or
# precision; each rejection is in row 1.
BAD_EXPONENT_FIELDS = [("XI", "N", 9, 0), ("XD", "N", 10, 3), ("XR", "N", 9, 0), ("XE", "N", 9, 0)]


def bad_exponent_rows():
    return [
        (1, 1.0, 1, 1),
        (Raw(b"12e-1", ERROR), Raw(b"2.5E-4", ERROR), Raw(b"1e9", ERROR), Raw(b"1e", ERROR)),
        (2, 2.0, 2, 2),
    ]


# N fields of precision 19 and 38 (DECIMAL128): the largest magnitudes their
# width holds, values past the Int64 range, exponents, blanks and '*' fill.
WIDE_FIELDS = [("ID", "N", 4, 0), ("W19", "N", 19, 0), ("W19S", "N", 20, 4), ("W38", "N", 38, 0),
               ("W38S", "N", 39, 10)]


def wide_rows():
    w = lambda text: Raw(text.encode("ascii"), decimal.Decimal(text))  # noqa: E731
    nines = lambda n: "9" * n  # noqa: E731
    # Row 7 holds negative coefficients of exactly each field's precision.
    return [
        (1, w(nines(19)), w(nines(15) + "." + nines(4)), w(nines(38)), w(nines(28) + "." + nines(10))),
        (2, w("-" + nines(18)), w("-" + nines(14) + "." + nines(4)), w("-" + nines(37)),
         w("-" + nines(27) + "." + nines(10))),
        (3, None, None, None, None),
        (4, w("9223372036854775808"), w("-0.0001"), w("1.5e30"), w("0.0000000001")),
        (5, w("0"), w("0.0000"), w("-18446744073709551616"), Raw(b"*" * 39, None)),
        (6, w("1"), w("1.5"), w("-1"), w("-1.5e-9")),
        (7, w("-1e18"), w("-1e14"), w("-1e37"), w("-1e27")),
    ]


# Row 1 of each field holds one digit more than its precision: N18 is a
# DECIMAL64 field beside the DECIMAL128 ones, for the same rejection.
BAD_WIDE_FIELDS = [("N18", "N", 19, 2), ("W19", "N", 19, 0), ("W19S", "N", 20, 4), ("W38", "N", 38, 0),
                   ("W38S", "N", 39, 10)]


def bad_wide_rows():
    return [
        (1.0, 1, 1.0, 1, 1.0),
        (Raw(b"1e16", ERROR), Raw(b"1e19", ERROR), Raw(b"1e15", ERROR), Raw(b"1e38", ERROR),
         Raw(b"-1e28", ERROR)),
        (2.0, 2, 2.0, 2, 2.0),
    ]


def attribute_json(ftype, decimals, value):
    if isinstance(value, Raw):
        value = None if value.value is ERROR else value.value
    if value is None or isinstance(value, bytes):
        return None
    if isinstance(value, decimal.Decimal):
        return str(value)
    if ftype == "D":
        return value.isoformat()
    if ftype == "C":
        # Character fields are trimmed of leading and trailing spaces (as
        # GDAL/shapelib and shp2pgsql do); an all-blank field is NULL.
        return value.strip(" ") or None
    if ftype in "NF" and decimals == 0:
        return int(value)
    return value


def generate(out: Path) -> dict:
    expected = {}
    for name, shape_type, records, fields, rows, deleted, cpg, encoding, ldid in datasets():
        stem = out / name
        write_shapefile(stem, shape_type, records)
        write_dbf(stem, fields, rows, deleted, encoding, ldid)
        cpg_path = stem.with_suffix(".cpg")
        if cpg is not None:
            cpg_path.write_text(cpg, encoding="ascii")
        elif cpg_path.exists():
            cpg_path.unlink()
        expected[name] = {
            "shape_type": shape_type,
            "fields": [{"name": f[0], "type": f[1], "width": f[2], "decimals": f[3]} for f in fields],
            "records": [
                {"wkt": wkt(shape_type, record), "deleted": i in deleted,
                 "attributes": {f[0]: attribute_json(f[1], f[3], v) for f, v in zip(fields, row)}}
                for i, (record, row) in enumerate(zip(records, rows))
            ],
        }
    (out / "expected.json").write_text(json.dumps(expected, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "expected_native.tsv").write_text(native_oracle(out), encoding="ascii")
    return expected


def native_oracle(out: Path) -> str:
    """Canonical per-cell values for the cugeo-geometry-cudf DBF reader test, derived
    independently from the written field bytes (Python int/Decimal/float/date
    parsing) except where a Raw row declares the reader must fail.

    value<TAB>dataset<TAB>live row<TAB>field<TAB>null | i:int | d:unscaled |
        f:binary64 bits hex | t:days | b:0/1 | s:UTF-8 hex
    error<TAB>dataset<TAB>field<TAB>live row
    """
    lines = []
    for name, shape_type, records, fields, rows, deleted, cpg, encoding, ldid in datasets():
        if name in ("unknown_cpg", "nocpg_nonascii", "bad_numeric"):
            continue
        data = (out / f"{name}.dbf").read_bytes()
        header_length, record_length = struct.unpack_from("<HH", data, 8)
        live = [i for i in range(len(rows)) if i not in deleted]
        for field_index, (fname, ftype, width, decimals) in enumerate(fields):
            offset = 1 + sum(f[2] for f in fields[:field_index])
            errors = [row for row, i in enumerate(live)
                      if isinstance(rows[i][field_index], Raw) and rows[i][field_index].value is ERROR]
            if errors:
                lines.append(f"error\t{name}\t{fname}\t{errors[0]}")
                continue
            for row, i in enumerate(live):
                start = header_length + i * record_length + offset
                raw = data[start:start + width]
                text = raw.strip(b" \0")
                if ftype == "C":
                    # A character field ends at its first NUL (shapelib/GDAL).
                    text = raw.split(b"\0")[0].strip(b" ")
                if ftype in "NF":
                    if not text or set(text) == {ord("*")}:
                        value = "null"
                    elif ftype == "F":
                        value = "f:" + struct.pack("<d", float(text.decode())).hex()
                    else:
                        with decimal.localcontext(decimal.Context(prec=80)):
                            scaled = decimal.Decimal(text.decode()).scaleb(decimals)
                        assert scaled == scaled.to_integral_value()
                        value = f"{'i' if decimals == 0 and width <= 18 else 'd'}:{int(scaled)}"
                elif ftype == "D":
                    if set(raw) <= {ord(" "), ord("0"), 0}:
                        value = "null"
                    else:
                        day = dt.date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
                        value = f"t:{(day - dt.date(1970, 1, 1)).days}"
                elif ftype == "L":
                    value = ("b:1" if raw in b"TtYy" else "b:0" if raw in b"FfNn" else "null")
                else:
                    value = f"s:{text.decode(encoding).encode('utf-8').hex()}" if text else "null"
                lines.append(f"value\t{name}\t{row}\t{fname}\t{value}")
    return "\n".join(lines) + "\n"


# ---- GDAL cross-check --------------------------------------------------------


def parse_wkt(text: str):
    """Nested lists of coordinate tuples; the geometry tag is returned apart."""
    text = text.strip()
    head, _, body = text.partition("(")
    tag = head.strip()
    if not body:
        return tag.replace(" EMPTY", "").strip(), []
    body = "(" + body
    tokens = body.replace("(", " ( ").replace(")", " ) ").replace(",", " , ").split()
    stack = [[]]
    number = []
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token in (")", ","):
            if number:
                stack[-1].append(tuple(float(v) for v in number))
                number = []
            if token == ")":
                done = stack.pop()
                stack[-1].append(done)
        else:
            number.append(token)
    return tag, stack[0][0]


def canonical(text: str | None, drop_zero_m: bool = False):
    """Tag and coordinates rounded to 14 significant digits (GDAL prints
    %.15g). With drop_zero_m, a ZM geometry whose M are all zero becomes Z:
    GDAL reports a record without the optional M section of a Z shape type
    with its layer's M dimension filled with 0, while the oracle keeps the
    record's own XYZ dimension."""
    if text is None or text == "":
        return None
    tag, value = parse_wkt(text)
    tag = " ".join(tag.split())

    def walk(v, f):
        return f(v) if isinstance(v, tuple) else [walk(x, f) for x in v]

    def flat(v):
        return [v] if isinstance(v, tuple) else [p for x in v for p in flat(x)]

    if drop_zero_m and tag.endswith(" ZM") and all(p[3] == 0 for p in flat(value)):
        tag, value = tag[:-3] + " Z", walk(value, lambda p: p[:3])
    value = walk(value, lambda p: tuple(float(f"{x:.14g}") for x in p))
    if tag.startswith("MULTIPOLYGON"):
        value = sorted(value)  # GDAL may order parts differently
    return tag, value


# Deliberate differences from GDAL, which reads integer-typed N fields with
# atoi-like parsing and stops at 'e': cuGeo evaluates the exponent exactly
# (1.5e3 in N(9,0) is 1500, not 1) and rejects values the field cannot hold.
GDAL_DIFFERENCES = {("exponents", "I9"), ("exponents", "I18")}

# Deliberate ring-grouping differences from GDAL 3.8 (organizePolygons), each
# pinned to GDAL's own answer so a GDAL change is noticed:
# - crossing: a counterclockwise ring whose bounding box leaves every
#   clockwise ring's box is not a hole of any of them; cuGeo promotes it to
#   its own polygon, GDAL attaches it as a hole of the single exterior.
# - zero_area: a zero-area ring is not counterclockwise, so cuGeo keeps it as
#   an exterior; GDAL makes the contained one a hole (and promotes the
#   uncontained spike, as cuGeo does).
# Both inputs are invalid polygons, and neither reading is more correct.
GDAL_GEOMETRY_DIFFERENCES = {
    ("grouping", "crossing"): "POLYGON ((0 0,0 10,10 10,10 0,0 0),(8 4,12 4,12 8,8 8,8 4))",
    ("grouping", "zero_area"): "MULTIPOLYGON (((0 0,0 10,10 10,10 0,0 0),(2 2,3 3,4 4,2 2)),((20 0,21 0,20 0,20 0)))",
}


def check_gdal(out: Path, expected: dict) -> int:
    ogr2ogr = shutil.which("ogr2ogr")
    if not ogr2ogr:
        print("ogr2ogr not found: GDAL cross-check skipped")
        return 0
    failures = 0
    for name, data in expected.items():
        if name in ("unknown_cpg", "nocpg_nonascii", "bad_numeric", "bad_values", "bad_cp1252",
                    "bad_exponents",
                    # GDAL reads N fields wider than 18 digits as binary64.
                    "wide_decimals", "bad_wide_decimals"):
            continue
        result = subprocess.run([ogr2ogr, "-f", "CSV", "/vsistdout/", str(out / f"{name}.shp"), "-lco", "GEOMETRY=AS_WKT"],
                                capture_output=True, check=True)
        rows = list(csv.DictReader(io.StringIO(result.stdout.decode("utf-8"))))
        live = [r for r in data["records"] if not r["deleted"]]
        if len(rows) != len(live):
            print(f"{name}: GDAL returned {len(rows)} rows, expected {len(live)}")
            failures += 1
            continue
        for i, (got, want) in enumerate(zip(rows, live)):
            pinned = GDAL_GEOMETRY_DIFFERENCES.get((name, want["attributes"].get("CASE")))
            if pinned is not None:
                if canonical(got["WKT"]) != canonical(pinned):
                    print(f"{name} row {i}: GDAL {got['WKT']!r} != pinned GDAL difference {pinned!r}")
                    failures += 1
            elif canonical(got["WKT"], drop_zero_m=True) != canonical(want["wkt"]):
                print(f"{name} row {i}: GDAL {got['WKT']!r} != oracle {want['wkt']!r}")
                failures += 1
            for field in data["fields"]:
                key, value = field["name"], want["attributes"][field["name"]]
                if (name, key) in GDAL_DIFFERENCES:
                    continue
                gdal = got[key]
                if value is None:
                    ok = gdal in ("", "0000/00/00", "?")
                elif field["type"] == "D":
                    ok = gdal.replace("/", "-") == value
                elif field["type"] == "L":
                    ok = gdal.upper() in (("T", "Y", "1", "TRUE") if value else ("F", "N", "0", "FALSE"))
                elif field["type"] == "C" and field["width"] > 255:
                    # shapelib ignores the Clipper width high byte and reads
                    # only width % 256 bytes of such a field.
                    ok = value.startswith(gdal)
                elif isinstance(value, int):
                    ok = gdal != "" and (int(gdal) == value if abs(value) < 2**63 and "." not in gdal and "e" not in gdal.lower() else float(gdal) == float(value))
                elif isinstance(value, float):
                    ok = math.isclose(float(gdal), value, rel_tol=0, abs_tol=1e-12)
                else:
                    ok = gdal == value
                if not ok:
                    print(f"{name} row {i} {key}: GDAL {gdal!r} != oracle {value!r}")
                    failures += 1
    print("GDAL cross-check:", "ok" if not failures else f"{failures} mismatches")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--check-gdal", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    expected = generate(args.out)
    return check_gdal(args.out, expected) if args.check_gdal else 0


if __name__ == "__main__":
    sys.exit(main())
