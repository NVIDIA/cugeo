#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the expected ST_ConvexHull rows of the cugeo-geometry-cuda SDK's convex hull test.

Owns `backends/cuda/tests/geometry/fixtures/convex-hull-oracle.tsv`
and the exact convex hull model that decides it. One line per WKT case (XY:
every family, EMPTY rows and EMPTY members, one, two and collinear distinct
points, repeated and signed-zero points, ties for the lowest point, holes
inside and outside their shell (a Polygon's hull reads only its shell, a
MultiPolygon's every ring), concave and non-dyadic rings, a 200-vertex ring,
an 80-point MultiPoint, a 6000-vertex scattered LineString, rows of more
than 1500 points (a lattice disk; repeats of a point before the two other
points of its line, of the lowest of three collinear points after the far
end, horizontally and vertically with a signed zero, before one other
point, and of a signed zero), which the SDK builds over several chunks,
coordinates near 1e300 and nearly collinear points; points whose orientations overflow or
underflow binary64, more than 50 points with repeats in a band falling more
steeply than 45 degrees, and a row on which GEOS reads past its input; XYM:
a Point, a MultiPoint, a LineString and POLYGON M EMPTY) gives the expected
hull as ST_GeometryType, ST_IsEmpty, member count and members
(`oracle_support.members`: every double is Python's round-trip repr of its
bits), its ST_Zmflag, and how PostGIS 3.6.4 / GEOS 3.14.1 answers it:

- `postgis`: the expected hull is PostGIS's ST_ConvexHull. For a case with
  a point, the exact model returns the same hull bit for bit.
- `defect`: PostGIS's ST_ConvexHull (the last column, as
  `type/empty/members/member_sequences`) is not the convex hull of the
  input; the expected hull is the exact model's. Every PostGIS answer that
  differs from the model must be one: one that is a convex hull of the input
  in another vertex order stops the generator.
- `crashes`: the case is never sent to the reference, because GEOS reads
  past the end of its point array on it and crashed the reference's
  backend; the expected hull is the exact model's.

The exact model is the convex hull in PostGIS's form with rational
arithmetic (`fractions.Fraction` of each binary64 coordinate): XY only; a
Polygon's shell or every ring of any other family; one distinct point is a
Point, two a LineString in input order, collinear points a LineString from
the lowest (least Y, then least X) to the other end, else the closed ring of
the strict extreme points clockwise from the lowest; each point is its first
occurrence, -0 equal to +0.

`convex-hull-manifest.json` beside the fixture records the reference
identity and the sha256 of the cases, of the capture SQL and of the fixture.
`check` reads files only: it rebuilds every row from the answers the fixture
records (PostGIS's hull of a `postgis` row, the recorded answer of a `defect`
row) and the exact model, by the rules above, compares the result with the
fixture, then checks the manifest (`oracle_support.check`).

Does not own: the capture SQL and manifest steps it shares
(`tools/oracle_support.py`) or the test that reads the fixture
(`backends/cuda/tests/sdk/geometry_functions.cpp`).

    uv run python tools/geometry_hull_oracle.py check
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "backends/cuda/tests/geometry/fixtures/convex-hull-oracle.tsv"
MANIFEST = FIXTURE.with_name("convex-hull-manifest.json")
GENERATOR = "tools/geometry_hull_oracle.py"
sys.path.insert(0, str(ROOT / "tools"))
from oracle_support import GEOMETRY_FIXTURE_FILES, check, geometry, members_sql  # noqa: E402


def points(coordinates: list[tuple[float, float]]) -> str:
    return ",".join(f"{x!r} {y!r}" for x, y in coordinates)


def multipoint(coordinates: list[tuple[float, float]]) -> str:
    return "MULTIPOINT(" + ",".join(f"({x!r} {y!r})" for x, y in coordinates) + ")"


def circle(count: int, radius: float, cx: float, cy: float) -> list[tuple[float, float]]:
    """A closed ring of `count` vertices on a circle, counterclockwise."""
    ring = [(cx + radius * math.cos(2 * math.pi * k / count),
             cy + radius * math.sin(2 * math.pi * k / count)) for k in range(count)]
    return ring + ring[:1]


def scattered(count: int) -> list[tuple[float, float]]:
    """`count` integer points of a 13 x 11 grid, repeating, in a scattered order."""
    return [(float((i * 7) % 13), float((i * 5) % 11)) for i in range(1, count + 1)]


def lattice_disk(count: int, radius: int) -> list[tuple[float, float]]:
    """The distinct points of `count` scattered lattice steps that lie in a disk of `radius`."""
    steps = [((i * 37) % (2 * radius + 1) - radius, (i * 91) % (2 * radius - 1) - radius + 1)
             for i in range(count)]
    return [(float(x), float(y)) for x, y in steps if x * x + y * y <= radius * radius]


def steep_sliver(count: int) -> list[tuple[float, float]]:
    """A band from (0 10) to (10 -5), every fourth point repeated: each inner point lies between
    the ends in X, Y, X-Y and X+Y, so GEOS's inner octolateral ring collapses to the two ends."""
    out = [(0.0, 10.0)]
    for k in range(1, count + 1):
        s = k / (count + 1)
        point = (round(10 * s, 2), round(10 - 15 * s + ((k * 7) % 5 - 2) * min(s, 1 - s), 2))
        out += [point, point] if k % 4 == 0 else [point]
    return out + [(10.0, -5.0)]


M = sys.float_info.max
FOOTPRINT = [
    (-71.1776585052917, 42.3902909739571), (-71.1776820268866, 42.3903701743239),
    (-71.1776063012595, 42.3903825660754), (-71.1775826583081, 42.3903033653531),
    (-71.1776585052917, 42.3902909739571),
]
STAR = [(0.0, 0.0), (5.0, 1.5), (10.0, 0.0), (8.5, 5.0), (10.0, 10.0), (5.0, 8.5), (0.0, 10.0),
        (1.5, 5.0), (0.0, 0.0)]

CASES = [
    ("point", "POINT(1 2)"),
    ("point-negative-zero", "POINT(-0 -0)"),
    ("point-empty", "POINT EMPTY"),
    ("multipoint-repeated", "MULTIPOINT((1 2),(1 2))"),
    ("multipoint-two-in-input-order", "MULTIPOINT((5 5),(0 0),(5 5))"),
    ("multipoint-signed-zero-first", "MULTIPOINT((-0 0),(0 0),(1 1))"),
    ("multipoint-signed-zero-ring", "MULTIPOINT((0 0),(-0 -0),(1 1),(2 0))"),
    ("multipoint-postgis-example", "MULTIPOINT((50 5),(150 30),(50 10),(10 10),(10 8),(100 190),(150 10))"),
    ("multipoint-collinear-edge", "MULTIPOINT((0 0),(2 0),(1 0),(0 2),(2 2))"),
    ("multipoint-lowest-tie", "MULTIPOINT((3 0),(1 5),(0 0))"),
    ("multipoint-triangle", "MULTIPOINT((0 0),(-1 0),(1 0),(0 1))"),
    ("multipoint-80", f"MULTIPOINT({','.join(f'({x!r} {y!r})' for x, y in scattered(80))})"),
    ("multipoint-overflow-collinear", f"MULTIPOINT(({-M!r} 0),({M!r} 0),({M!r} {M!r}))"),
    ("multipoint-overflow-filter", f"MULTIPOINT((0.1 1e-323),({M!r} 0),(1e+200 1e+154))"),
    ("multipoint-overflow-radial-order",
     f"MULTIPOINT(({-M!r} {-M!r}),({M / 2!r} {-M!r}),(0 {M / 2!r}),({-M!r} 0))"),
    ("multipoint-subnormal-triangle", "MULTIPOINT((0 0),(2e-323 0),(0 2e-323))"),
    ("multipoint-extreme-radial-sort",
     f"MULTIPOINT(({-M / 2!r} 1e+150),({-M / 2!r} -5e-324),(0.1 2e-323),(5e-324 0.1),(-1e-150 1),"
     f"(-0 3),(2e-323 3),(3 1e+16),(-1e+300 -5e-324),(1e-150 {-M!r}),(-1 1e+308),(3 {M / 2!r}),"
     f"(1e+200 0.1),(1e+150 1),(1 -1e-150),(-0 1e-323),(7 -1e-150),(-0 {-M / 2!r}),(1 7),"
     "(1e+150 1e-300))"),
    ("multipoint-steep-sliver-repeats",
     f"MULTIPOINT({','.join(f'({x!r} {y!r})' for x, y in steep_sliver(60))})"),
    ("multipoint-collinear-reduced",
     f"MULTIPOINT((0 0),(1 1),{','.join(f'({k / 64!r} {k / 64!r})' for k in range(1, 60))})"),
    ("multipoint-reads-past-input",
     "MULTIPOINT((1e-300 -1e-150),(7 -1.7976931348623157e+308),(1e+200 -1e+308),"
     "(-1e-150 1.0000000000000002e+16),(1e+16 -8.988465674311579e+307),"
     "(1e+300 -8.988465674311579e+307),(1e+308 -5e-324),(0 -1e+154),"
     "(2e-323 -8.988465674311579e+307),(-1e+300 -1e-150),(-5e-324 0),(-0 0.1),"
     "(-1 5e-324),(8.988465674311579e+307 1.7976931348623157e+308),(-1e+154 2e-323),"
     "(-1e+308 1e+308),(7 -1e+300),(0.1 1),(1e+308 -1e+308),"
     "(-8.988465674311579e+307 1e+200),(-1e+154 1e+300),(-1.7976931348623157e+308 1),"
     "(1e+200 -5e-324),(1e+308 -1.7976931348623157e+308),"
     "(1e+16 -8.988465674311579e+307),(1e-323 -1),(1e-300 -1e+308),(0.3 -1e+154),"
     "(8.988465674311579e+307 1.7976931348623157e+308),"
     "(8.988465674311579e+307 8.988465674311579e+307),(1e+200 1e-150),(7 0.3),"
     "(1e-323 -1.7976931348623157e+308),(1e+16 0.3),(1 -1e+308),"
     "(0.3 8.988465674311579e+307),(1 7),(3 -1e+154),(-1.7976931348623157e+308 1e-323),"
     "(7 0.1),(1e+150 -1e+308),(2.2250738585072014e-308 -1.7976931348623157e+308),"
     "(1.7976931348623157e+308 1e+16),(1e+16 1.0000000000000002e+16),"
     "(-1.7976931348623157e+308 2e-323),(1e+308 1e+300),(1e+150 1e+200),"
     "(1.7976931348623157e+308 -8.988465674311579e+307),(-1 -1e-150))"),
    ("multipoint-empty-member", "MULTIPOINT(EMPTY,(1 1),(2 2))"),
    ("multipoint-every-empty", "MULTIPOINT(EMPTY,EMPTY)"),
    ("multipoint-empty", "MULTIPOINT EMPTY"),
    ("linestring-two", "LINESTRING(5 5,0 0)"),
    ("linestring-collinear", "LINESTRING(5 5,0 0,2 2)"),
    ("linestring-collinear-repeated", "LINESTRING(2 2,5 5,0 0,1 1)"),
    ("linestring-vertical", "LINESTRING(0 5,0 0,0 3)"),
    ("linestring-falling", "LINESTRING(0 5,5 0,2 3)"),
    ("linestring-triangle", "LINESTRING(0 0,1 1,0 1)"),
    ("linestring-nearly-collinear", "LINESTRING(0 0,1 1,2 2.0000000000000004,3 3)"),
    ("linestring-6000-scattered",
     f"LINESTRING({points([(float(k * 7919 % 6007), float(k * 37 % 101)) for k in range(6000)])})"),
    ("linestring-empty", "LINESTRING EMPTY"),
    ("multipoint-3000-lattice-disk", multipoint(lattice_disk(3000, 120))),
    ("multipoint-1500-collinear-repeats-first",
     multipoint([(2.0, 2.0)] * 1500 + [(0.0, 0.0), (1.0, 1.0)])),
    ("multipoint-1500-collinear-lowest-repeated",
     multipoint([(2.0, 2.0)] + [(0.0, 0.0)] * 1500 + [(1.0, 1.0)])),
    ("multipoint-1500-vertical-signed-zero-lowest-repeated",
     multipoint([(0.0, 5.0)] + [(0.0, -0.0)] * 1500 + [(0.0, 1.0)])),
    ("multipoint-1500-two-points", multipoint([(5.0, 5.0)] * 1500 + [(0.0, 0.0)])),
    ("multipoint-1500-signed-zero-repeats",
     multipoint([(3.0, 0.0), (-0.0, -0.0)] + [(0.0, 0.0)] * 1500 + [(0.0, 3.0)])),
    ("multilinestring-empty-member", "MULTILINESTRING((0 0,1 1),EMPTY,(2 2,3 3,4 2))"),
    ("multilinestring-every-empty", "MULTILINESTRING(EMPTY,EMPTY)"),
    ("polygon-clockwise", "POLYGON((0 0,0 10,10 10,10 0,0 0))"),
    ("polygon-counterclockwise", "POLYGON((0 0,10 0,10 10,0 10,0 0))"),
    ("polygon-collinear-vertex", "POLYGON((0 0,5 0,10 0,10 10,0 10,0 0))"),
    ("polygon-hole-inside", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,2 4,4 4,4 2,2 2))"),
    ("polygon-hole-outside", "POLYGON((0 0,10 0,10 10,0 10,0 0),(20 20,21 20,21 21,20 20))"),
    ("polygon-degenerate-shell-and-hole", "POLYGON((0 0,1 1,1 1,0 0),(5 5,6 7,8 5,5 5))"),
    ("polygon-concave-star", f"POLYGON(({points(STAR)}))"),
    ("polygon-footprint", f"POLYGON(({points(FOOTPRINT)}))"),
    ("polygon-circle-200", f"POLYGON(({points(circle(200, 10.0, 3.25, -7.5))}))"),
    ("polygon-huge", "POLYGON((0 0,1e300 0,0 1e300,0 0))"),
    ("polygon-empty", "POLYGON EMPTY"),
    ("multipolygon-empty-member", "MULTIPOLYGON(EMPTY,((0 0,1 0,1 1,0 0)))"),
    ("multipolygon-collinear-parts", "MULTIPOLYGON(((0 0,1 1,1 1,0 0)),((3 3,4 4,4 4,3 3)))"),
    ("multipolygon-two", "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((3 3,5 3,5 6,3 3),(3.5 3.5,4 3.5,4 4,3.5 3.5)))"),
    ("multipolygon-hole-outside", "MULTIPOLYGON(((0 0,1 0,1 1,0 0),(5 5,6 5,6 6,5 5)))"),
    ("multipolygon-degenerate-shell-and-hole", "MULTIPOLYGON(((0 0,1 1,1 1,0 0),(5 5,6 7,8 5,5 5)))"),
    ("multipolygon-every-empty", "MULTIPOLYGON(EMPTY,EMPTY)"),
    ("multipolygon-empty", "MULTIPOLYGON EMPTY"),
    ("point-m", "POINT M (1 2 3)"),
    ("multipoint-m", "MULTIPOINT M ((0 0 1),(2 0 2))"),
    ("linestring-m", "LINESTRING M (0 0 1,1 1 2,0 1 3)"),
    ("polygon-m-empty", "POLYGON M EMPTY"),
]


# Never sent to the reference: GEOS 3.14.1's radial sort reads past the end of
# its point array on these, and one crashed the reference's backend.
CRASHES = {"multipoint-reads-past-input"}

TOKEN = re.compile(r"[A-Za-z]+|[-+0-9.eE]+|[(),]")


def parse(wkt: str) -> list[list[list[tuple[float, float]]]]:
    """A WKT's members, each its sequences of XY points (M dropped; an EMPTY member has none):
    the Point, LineString and Polygon families and their Multi forms."""
    tokens = TOKEN.findall(wkt)
    if "".join(tokens) != re.sub(r"\s+", "", wkt):
        raise SystemExit(f"cannot read {wkt}")
    tokens.reverse()

    def take(expected: str | None = None) -> str:
        token = tokens.pop()
        if expected is not None and token.upper() != expected:
            raise SystemExit(f"{wkt}: expected {expected}, found {token}")
        return token

    def items(item):
        """A parenthesized, comma-separated list of `item`, or [] for EMPTY."""
        if tokens[-1].upper() == "EMPTY":
            take()
            return []
        take("(")
        out = [item()]
        while take() == ",":
            out.append(item())
        return out

    def point() -> tuple[float, float]:
        ordinates = []
        while tokens[-1] not in (",", ")"):
            ordinates.append(float(take()))
        return ordinates[0], ordinates[1]

    def sequence() -> list[tuple[float, float]]:
        return items(point)

    def multipoint_member() -> list[list[tuple[float, float]]]:
        if tokens[-1].upper() == "EMPTY":
            take()
            return []
        if tokens[-1] == "(":
            return [sequence()]
        return [[point()]]

    family = take().upper()
    if tokens[-1].upper() == "M":
        take()
    if family in ("POINT", "LINESTRING"):
        found = [[sequence()]]
    elif family == "POLYGON":
        found = [items(sequence)]
    elif family == "MULTIPOINT":
        found = items(multipoint_member)
    elif family == "MULTILINESTRING":
        found = [[s] for s in items(sequence)]
    elif family == "MULTIPOLYGON":
        found = items(lambda: items(sequence))
    else:
        raise SystemExit(f"{wkt}: unsupported family")
    if tokens:
        raise SystemExit(f"trailing text in {wkt}")
    return [[s for s in member if s] for member in found]


def orientation(a, b, c) -> int:
    """Exact sign of the turn a -> b -> c: 1 left, -1 right, 0 collinear."""
    d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (d > 0) - (d < 0)


def exact(point: tuple[float, float]) -> tuple[Fraction, Fraction]:
    return Fraction(point[0]), Fraction(point[1])


def model(wkt: str) -> list[tuple[float, float]] | None:
    """The exact convex hull of a WKT in PostGIS's form as its vertices (a Polygon's ring closed),
    or None when it has no point."""
    found = parse(wkt)
    if wkt.upper().startswith("POLYGON"):
        found = [member[:1] for member in found]
    distinct: list[tuple[float, float]] = []
    seen = set()
    for member in found:
        for sequence in member:
            for point in sequence:
                if exact(point) not in seen:
                    seen.add(exact(point))
                    distinct.append(point)
    if len(distinct) <= 2:
        return distinct or None
    ordered = sorted(distinct, key=exact)
    chain: list[tuple[float, float]] = []
    for point in ordered:
        while len(chain) >= 2 and orientation(exact(chain[-2]), exact(chain[-1]), exact(point)) <= 0:
            chain.pop()
        chain.append(point)
    floor = len(chain) + 1
    for point in reversed(ordered[:-1]):
        while len(chain) >= floor and orientation(
                exact(chain[-2]), exact(chain[-1]), exact(point)) <= 0:
            chain.pop()
        chain.append(point)
    chain.pop()
    start = min(range(len(chain)), key=lambda i: (exact(chain[i])[1], exact(chain[i])[0]))
    if len(chain) == 2:
        return [chain[start], chain[1 - start]]
    clockwise = [chain[(start - k) % len(chain)] for k in range(len(chain))]
    return clockwise + clockwise[:1]


def row(hull: list[tuple[float, float]]) -> list[str]:
    """`type empty members member_sequences zmflag` of a model hull."""
    kind = {1: "ST_Point", 2: "ST_LineString"}.get(len(hull), "ST_Polygon")
    return [kind, "f", "1", ",".join(f"{x!r} {y!r}" for x, y in hull), "0"]


def strict_ring(points: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    """A closed ring's vertices without its closing point, its repeats and each vertex strictly
    between its two neighbors on their line. A vertex where the ring turns back on itself (a
    spike) stays, so such a ring is never the convex hull."""
    ring = [p for i, p in enumerate(points[:-1]) if p != points[i - 1 if i else -2]]
    changed = True
    while changed and len(ring) >= 3:
        changed = False
        for i in range(len(ring)):
            before, at, after = ring[i - 1], ring[i], ring[(i + 1) % len(ring)]
            if orientation(before, at, after) == 0 and min(before, after) < at < max(before, after):
                del ring[i]
                changed = True
                break
    return ring


def is_hull(answer: list[str], hull: list[tuple[float, float]]) -> bool:
    """Whether a reference row (`type empty members member_sequences`) is, as a point set, the
    convex hull whose PostGIS form is `hull`."""
    kind, empty, count, listed = answer
    if empty != "f" or count != "1" or "|" in listed or ";" in listed:
        return False
    got = [exact(tuple(map(float, p.split()))) for p in listed.split(",")]
    want = [exact(p) for p in hull]
    if kind == "ST_Point" or len(want) == 1:
        return kind == "ST_Point" and len(want) == 1 and got == want
    if kind == "ST_LineString" or len(want) == 2:
        return (kind == "ST_LineString" and len(want) == 2 and {got[0], got[-1]} == set(want)
                and all(orientation(want[0], want[1], p) == 0 and min(want) <= p <= max(want)
                        for p in got))
    if kind != "ST_Polygon" or got[0] != got[-1]:
        return False
    ring, target = strict_ring(got), want[:-1]
    for candidate in (ring, ring[::-1]):
        for shift in range(len(candidate)):
            if candidate[shift:] + candidate[:shift] == target:
                return True
    return False


def hulls() -> list[str]:
    """The ST_ConvexHull expression of each case sent to the reference."""
    return [f"ST_ConvexHull({geometry(wkt)})" for name, wkt in CASES if name not in CRASHES]


def flags_sql() -> str:
    values = ",\n".join(f"({i}, {h})" for i, h in enumerate(hulls()))
    return f"WITH c(i, g) AS (VALUES {values}) SELECT ST_Zmflag(g) FROM c ORDER BY i;"


def capture_sql() -> str:
    """The SQL the capture sent, in order, which the manifest pins."""
    return members_sql(hulls()) + flags_sql()


def recorded() -> dict[str, list[str]]:
    """Each queried case's reference answer as the fixture records it:
    `type empty members member_sequences zmflag`."""
    out = {}
    for line in FIXTURE.read_text(encoding="utf-8").splitlines()[1:]:
        name, _, kind, empty, count, listed, flag, reference, postgis = line.split("\t")
        if reference == "postgis":
            out[name] = [kind, empty, count, listed, flag]
        elif reference == "defect":
            out[name] = [*postgis.split("/"), flag]
    return out


def rows(answers: dict[str, list[str]]) -> list[str]:
    """The fixture's lines from each queried case's reference answer and the exact model."""
    out = ["case\twkt\ttype\tempty\tmembers\tmember_sequences\tzmflag\treference\tpostgis"]
    for name, wkt in CASES:
        hull = model(wkt)
        if name in CRASHES:
            if hull is None:
                raise SystemExit(f"{name}: a case kept from the reference needs a point")
            out.append("\t".join([name, wkt, *row(hull), "crashes", "-"]))
            continue
        answer = answers[name]
        if hull is None or answer == row(hull):
            out.append("\t".join([name, wkt, *answer, "postgis", "-"]))
        elif is_hull(answer[:4], hull):
            raise SystemExit(f"{name}: the reference answer is the same convex hull in another geometry "
                             "type or vertex order than the model's; the model must produce the "
                             "reference's type and vertex order")
        else:
            out.append("\t".join([name, wkt, *row(hull), "defect", "/".join(answer[:4])]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("mode", choices=("check",))
    parser.parse_args()
    if rows(recorded()) != FIXTURE.read_text(encoding="utf-8").splitlines():
        print(f"{FIXTURE.name}: a row differs from what its recorded answer and the exact model give",
              file=sys.stderr)
        return 1
    return check(MANIFEST, GENERATOR, {FIXTURE: [list(case) for case in CASES]}, capture_sql,
                 GEOMETRY_FIXTURE_FILES)


if __name__ == "__main__":
    sys.exit(main())
