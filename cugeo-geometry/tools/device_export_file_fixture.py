#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and offline checks of the device-export local-file fixture.

crates/execution/tests/fixtures/device-export holds values.parquet
(input-model values; host/device export differential, no SQL oracle) and
planar.parquet with geometry-postgis.json (pinned SQL geometry bytes).
Unary ST_GeomFromWKB over SRID-less XY WKB gives SRID 0, so ISO WKB and
EWKB coincide. Geometry columns are plain binary without GeoParquet metadata.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "crates/execution/tests/fixtures/device-export"
GENERATOR = "tools/device_export_file_fixture.py"
sys.path.insert(0, str(REPO / "tools"))

import oracle_manifest  # noqa: E402


def point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def ring(points: list[tuple[float, float]]) -> bytes:
    return struct.pack("<I", len(points)) + b"".join(struct.pack("<dd", *p) for p in points)


def linestring(points: list[tuple[float, float]]) -> bytes:
    return struct.pack("<BI", 1, 2) + ring(points)


def polygon(rings: list[list[tuple[float, float]]]) -> bytes:
    return struct.pack("<BII", 1, 3, len(rings)) + b"".join(ring(r) for r in rings)


def multi(code: int, parts: list[bytes]) -> bytes:
    return struct.pack("<BII", 1, code, len(parts)) + b"".join(parts)


SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (0.0, 0.0)]
HOLE = [(1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (1.0, 1.0)]
GEOMETRY = [
    point(1.0, 2.0),
    linestring([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]),
    polygon([SQUARE, HOLE]),
    multi(6, [polygon([SQUARE]), polygon([[(5.0, 5.0), (6.0, 5.0), (6.0, 6.0), (5.0, 5.0)]])]),
    point(float("nan"), float("nan")),
    struct.pack("<BII", 1, 3, 0),
    struct.pack("<BII", 1, 2, 0),
    struct.pack("<BII", 1, 6, 0),
    point(-180.0, -90.0),
    None,
]


NAN = math.nan
PLANAR = [
    point(1.0, -2.0),
    linestring([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]),
    polygon([SQUARE, HOLE]),
    multi(6, [polygon([SQUARE]), polygon([[(5.0, 5.0), (6.0, 5.0), (6.0, 6.0), (5.0, 5.0)]])]),
    point(NAN, NAN),
    struct.pack("<BII", 1, 3, 0),
    struct.pack("<BII", 1, 2, 0),
    struct.pack("<BII", 1, 6, 0),
    struct.pack(">BIdd", 0, 1, 3.25, -4.5),
    None,
]
GEOMETRY_FILES = {"planar": PLANAR}
ORACLES = {
    "iso_wkb": "ST_AsBinary(ST_GeomFromWKB(geom))",
    "ewkb": "ST_AsEWKB(ST_GeomFromWKB(geom))",
}


def geometry_table(rows: list) -> pa.Table:
    return pa.table({
        "id": pa.array(range(len(rows)), type=pa.int64()),
        "geom": pa.array(rows, type=pa.binary()),
    })


def capture_statements() -> dict[tuple[str, str], str]:
    """The statement that captures each oracle of each geometry file, by (file, oracle), in the
    order the capture ran them."""
    statements = {}
    for file, geometry in GEOMETRY_FILES.items():
        rows = ",".join(
            f"({index}, {'NULL' if value is None else repr(value.hex())})"
            for index, value in enumerate(geometry))
        for name, expression in ORACLES.items():
            statements[file, name] = (
                f"SELECT encode({expression}, 'hex') FROM (VALUES {rows}) AS d(id, hex),"
                " LATERAL (SELECT decode(hex, 'hex') AS geom) AS g ORDER BY id;")
    return statements


def capture_sql() -> str:
    """Every statement of the reference capture, in order, one per line."""
    return "".join(f"{statement}\n" for statement in capture_statements().values())


def table() -> pa.Table:
    columns = {
        "id": pa.array(range(10), type=pa.int64()),
        "b": pa.array([True, False, True, None, False, True, False, True, False, None]),
        "i4": pa.array([0, 1, -1, 2**31 - 1, -(2**31), 7, 8, 9, 10, None], type=pa.int32()),
        "i8": pa.array([0, 1, -1, 2**63 - 1, -(2**63), 7, 8, 9, 10, None], type=pa.int64()),
        "f8": pa.array([0.0, -0.0, 1.5, -2.25, 1e308, -1e-308, 3.0, 4.0, 5.0, None]),
        "d10": pa.array(
            [Decimal(v) if v is not None else None for v in
             ["0.00", "0.01", "-0.01", "99999999.99", "-99999999.99", "12.50", "1.00", "2.00", "3.00", None]],
            type=pa.decimal128(10, 2),
        ),
        "d18": pa.array(
            [Decimal(v) if v is not None else None for v in
             ["0", "999999999999.999999", "-999999999999.999999", "0.000001", "-0.000001",
              "1", "2", "3", "4", None]],
            type=pa.decimal128(18, 6),
        ),
        "t": pa.array(["a", "", "é", "日本語", "emoji \U0001F642", "tab\tx", "x", "y", "z", None]),
        "bin": pa.array([b"", b"\x00", b"\x00\xff", b"abc", b"\x01" * 9, b"d", b"e", b"f", b"g", None],
                        type=pa.binary()),
        "geom": pa.array(GEOMETRY, type=pa.binary()),
        "dt": pa.array([date(1970, 1, 1), date(1969, 12, 31), date(2000, 2, 29), date(1900, 1, 1),
                        date(2262, 4, 11), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4),
                        date(2024, 1, 5), None], type=pa.date32()),
        "ts_ms": pa.array([datetime(1970, 1, 1), datetime(1969, 12, 31, 23, 59, 59, 999000),
                           datetime(2000, 2, 29, 12, 0, 0, 1000), datetime(1900, 1, 1),
                           datetime(2262, 4, 11), datetime(2024, 1, 2), datetime(2024, 1, 3),
                           datetime(2024, 1, 4), datetime(2024, 1, 5), None],
                          type=pa.timestamp("ms")),
        "ts_us": pa.array([datetime(1970, 1, 1), datetime(1969, 12, 31, 23, 59, 59, 999999),
                           datetime(2000, 2, 29, 12, 0, 0, 1), datetime(1900, 1, 1),
                           datetime(2262, 4, 11), datetime(2024, 1, 2, 0, 0, 0, 5),
                           datetime(2024, 1, 3), datetime(2024, 1, 4), datetime(2024, 1, 5), None],
                          type=pa.timestamp("us")),
    }
    return pa.table(columns)


def _oracle_text(oracles: dict) -> str:
    return json.dumps(oracles, indent=1, sort_keys=True) + "\n"


def check_fixture() -> None:
    oracle_manifest.check(FIXTURE, json.loads((FIXTURE / "manifest.json").read_text()),
                          fields={"generator": GENERATOR}, capture=capture_sql())
    oracle_manifest.check_table("values.parquet", pq.read_table(FIXTURE / "values.parquet"), table())
    for file, geometry in GEOMETRY_FILES.items():
        oracle_manifest.check_table(f"{file}.parquet", pq.read_table(FIXTURE / f"{file}.parquet"),
                                    geometry_table(geometry))
    print(f"{FIXTURE.name}: ok")
