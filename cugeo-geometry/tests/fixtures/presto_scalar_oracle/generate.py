#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the Presto scalar oracle (presto_scalar_oracle.inc) of Area, NPoints, Centroid and Distance.

The cugeo-geometry-velox GPU example (backends/velox/examples/cudf_functions.cpp) compares each case's
`ST_Area(g)`, `ST_NumPoints(g)` and `ST_Centroid(g)`, g = `ST_GeomFromBinary(wkb)`, and each ordered pair's
`ST_Distance(a, b)`, with the rows the pinned Presto coordinator and Velox native CPU worker (`PIN`)
answered outside the repository on the SQL of `scalar_sql` and `distance_sql`. VALUES forces worker evaluation; a malformed geometry produced the worker's WKB parse
error. Area is binary64 bits and centroid WKB, which preserves XY and distinguishes NULL from POINT
EMPTY. Area and count are NULL together, with a NULL centroid for either. A distance is binary64 bits, NULL
when either operand is NULL or EMPTY. The tolerance scale S is the largest finite input ordinate magnitude,
of the pair for a distance. The fixture records the pinned images, commits, linked
geometry library version and corpus hash. `check` reads presto_scalar_oracle.inc only and fails
unless its rows are CASES in order, its distance rows are every ordered pair of CASES in order with the
pair's scale and NULL exactly where an operand is NULL or EMPTY, its corpus hash is `corpus_sha256(CASES)`
and its provenance names every pin:

    uv run python tests/fixtures/presto_scalar_oracle/generate.py check
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORACLE = HERE / "presto_scalar_oracle.inc"
PIN = {
    "worker": "sha256:c25adfea4c71dc4eb456fc0156db7cb415021483157722b14fd4aaee5d9f7edc",
    "coordinator": "sha256:52935e9b069de8ee0d8b02c47117622556d980c382a1bd34d45870da20d29d53",
    "presto": "3e3869e5df527421d7049320708ecd64deb27234",
    "velox": "93d1786dc4c2b10ec4c45e6a0a4f3dacac1494f2",
}
HASH = re.compile(r"^// Corpus SHA-256 ([0-9a-f]{64})\.$", re.M)
ROW = re.compile(r'^    \{"([^"]*)", (\d+), (nullptr|"[0-9a-f]*"), ', re.M)
DISTANCE_ROW = re.compile(r"^    \{(\d+), (\d+), (true|false), \S+, (\S+)\},$", re.M)
POINT, POLYGON = 1, 3
NAN = math.nan


def header(type_code: int, srid: int | None) -> bytes:
    """Little-endian byte order and type word, with the EWKB SRID flag and word when srid is given."""
    flag = 0x20000000 if srid is not None else 0
    return b"\x01" + struct.pack("<I", type_code | flag) + (struct.pack("<I", srid) if srid is not None else b"")


def point(type_code: int, *ordinates: float) -> str:
    return (header(type_code, None) + struct.pack(f"<{len(ordinates)}d", *ordinates)).hex()


def polygon(type_code: int, *rings: tuple[tuple[float, ...], ...], srid: int | None = None) -> str:
    out = header(type_code, srid) + struct.pack("<I", len(rings))
    for ring in rings:
        out += struct.pack("<I", len(ring)) + b"".join(struct.pack(f"<{len(v)}d", *v) for v in ring)
    return out.hex()


SQUARE = ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0), (0.0, 0.0))
HOLE = ((1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (2.0, 1.0), (1.0, 1.0))
SECOND_HOLE = ((3.0, 0.5), (3.0, 1.5), (3.5, 1.5), (3.5, 0.5), (3.0, 0.5))

# (name, declared family, WKB hex or None for a NULL row).
CASES = [
    ("ccw_polygon", POLYGON, polygon(3, SQUARE)),
    ("cw_polygon", POLYGON, polygon(3, SQUARE[::-1])),
    ("holed_polygon", POLYGON, polygon(3, SQUARE, HOLE)),
    ("two_holed_polygon", POLYGON, polygon(3, SQUARE, HOLE, SECOND_HOLE)),
    ("bowtie_polygon", POLYGON, polygon(3, ((0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0), (0.0, 0.0)))),
    ("zero_area_polygon", POLYGON, polygon(3, ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (0.0, 0.0)))),
    ("empty_polygon", POLYGON, polygon(3)),
    ("null", POLYGON, None),
    ("z_polygon", POLYGON, polygon(1003, tuple((x, y, 7.0) for x, y in SQUARE))),
    ("ewkb_srid_4326_polygon", POLYGON, polygon(3, SQUARE, srid=4326)),
    ("point", POINT, point(1, 1.0, 2.0)),
    ("empty_point", POINT, point(1, NAN, NAN)),
    ("z_point", POINT, point(1001, 1.0, 2.0, 3.0)),
    ("nan_point", POINT, point(1, NAN, 1.0)),
]


def xy_rings(data: str) -> list[list[tuple[float, float]]]:
    """The XY vertices of a case's little-endian Point or Polygon WKB, one list per ring (a Point: one ring
    of its one vertex, empty for POINT EMPTY)."""
    raw = bytes.fromhex(data)
    word = struct.unpack_from("<I", raw, 1)[0]
    offset = 5 + 4 * bool(word & 0x20000000)
    code = word & 0x0FFFFFFF
    width = 8 * (2 + (code // 1000 in (1, 2)) + 2 * (code // 1000 == 3))
    if code % 1000 == POINT:
        x, y = struct.unpack_from("<2d", raw, offset)
        return [] if math.isnan(x) and math.isnan(y) else [[(x, y)]]
    rings = []
    for _ in range(struct.unpack_from("<I", raw, offset)[0]):
        count = struct.unpack_from("<I", raw, offset + 4)[0]
        rings.append([struct.unpack_from("<2d", raw, offset + 8 + width * i) for i in range(count)])
        offset += 4 + width * count
    return rings


def scale(data: str | None) -> float:
    """S: the largest finite XY coordinate magnitude of the case's input, 0 for none."""
    return max((abs(v) for ring in xy_rings(data) for vertex in ring for v in vertex if math.isfinite(v)),
               default=0.0) if data else 0.0


def corpus_sha256(cases: list[tuple[str, int, str | None]]) -> str:
    """The SHA-256 of the cases as canonical JSON, recorded in the oracle it generates."""
    text = json.dumps([list(case) for case in cases], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def values(rows: list[str | None]) -> str:
    return ", ".join(f"({i}, {'CAST(NULL AS varbinary)' if row is None else f'from_hex({row!r})'})"
                     for i, row in enumerate(rows))


def scalar_sql() -> str:
    """The query that evaluated every case: one row per case, its index, the hex of its area's bits, its
    point count and the hex of its centroid's WKB."""
    return ("SELECT i, to_hex(to_ieee754_64(st_area(g))), st_numpoints(g), to_hex(st_asbinary(st_centroid(g))) "
            f"FROM (SELECT i, st_geomfrombinary(w) AS g FROM (VALUES {values([case[2] for case in CASES])}) t(i, w)) "
            "ORDER BY i")


def distance_sql() -> str:
    """The query that evaluated every ordered pair of the cases: both indices and the hex of the distance's
    bits."""
    source = (f"(SELECT i, st_geomfrombinary(w) AS g FROM (VALUES {values([case[2] for case in CASES])}) t(i, w))")
    return ("SELECT a.i, b.i, to_hex(to_ieee754_64(st_distance(a.g, b.g))) "
            f"FROM {source} a CROSS JOIN {source} b ORDER BY a.i, b.i")


def decodes_empty(data: str | None) -> bool:
    """Whether Velox decodes the case as NULL or EMPTY: a NULL row, an EMPTY Point or Polygon, or a Point with a
    NaN ordinate."""
    if data is None:
        return True
    rings = xy_rings(data)
    return not rings or (len(rings[0]) == 1 and any(math.isnan(v) for v in rings[0][0]))


def mismatches(text: str, cases: list = CASES) -> list[str]:
    """Every way the oracle `text` differs from `cases` and `PIN`; empty when it records them."""
    found = [f"no provenance for {pin}" for pin in PIN.values() if pin not in text]
    hashes = HASH.findall(text)
    if len(hashes) != 1:
        found.append(f"{len(hashes)} corpus hash lines")
    elif hashes[0] != corpus_sha256(cases):
        found.append(f"corpus hash {hashes[0]} is not the hash of the cases")
    rows = [(name, int(family), None if data == "nullptr" else data.strip('"'))
            for name, family, data in ROW.findall(text)]
    if not rows:
        found.append("no rows")
    if rows != [tuple(case) for case in cases]:
        found.append(f"rows {rows} are not the cases {cases}")
    pairs = [(int(left), int(right), present == "true", float.fromhex(s))
             for left, right, present, s in DISTANCE_ROW.findall(text)]
    wanted = [(i, j, not (decodes_empty(a[2]) or decodes_empty(b[2])), max(scale(a[2]), scale(b[2])))
              for i, a in enumerate(cases) for j, b in enumerate(cases)]
    if pairs != wanted:
        found.append("distance rows are not every ordered pair of the cases, in order, with the pair's scale and "
                     "NULL exactly where an operand is NULL or EMPTY")
    return found


def main() -> int:
    if sys.argv[1:] != ["check"]:
        raise SystemExit("usage: generate.py check")
    found = mismatches(ORACLE.read_text(encoding="utf-8"))
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    print(f"Presto scalar oracle: {len(CASES)} cases and {len(CASES) ** 2} distance pairs agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
