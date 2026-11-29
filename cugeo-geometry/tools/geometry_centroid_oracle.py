#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check exact centroid fixtures with stored SQL reference answers.

Owns centroid-oracle.tsv and centroid-oracle-manifest.json under
backends/cuda/tests/geometry/fixtures. Rows carry a named geometry,
the stored SQL XY (`-` when absent), exact-model XY rounded to binary64,
and the simplicity flag for rings of nonzero area. That flag controls
whether the CENTROID tolerance applies.

Inputs are WKT, `zigzag N OX OY` (an offset x-monotone ring with N + 1
vertices), or `repeat N X Y` (the origin and N copies of (X Y)).
The exact model treats binary64 inputs as rationals and computes
length square roots to 80 significant digits. Ordinates outside the
binary64 range saturate at the finite endpoint of their sign.

`generate` recomputes the model, retaining captured answers for unchanged
case names and geometries. `check` verifies stored files without executing
the reference.
"""

from __future__ import annotations

import argparse
import decimal
import itertools
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import oracle_manifest  # noqa: E402
from oracle_support import GEOMETRY_FIXTURE_FILES, check, geometry, rendered_fields  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "backends/cuda/tests/geometry/fixtures"
FIXTURE = DIRECTORY / "centroid-oracle.tsv"
MANIFEST = DIRECTORY / "centroid-oracle-manifest.json"
GENERATOR = "tools/geometry_centroid_oracle.py"

UTM = (500000, 5000000)
MAX = repr(sys.float_info.max)


def scaled(power: int, wkt: str) -> str:
    """`wkt` with every number multiplied by 2^power, exactly."""
    return re.sub(r"-?[0-9.]+(?:e[-+]?[0-9]+)?", lambda m: repr(math.ldexp(float(m.group()), power)), wkt)


BELOW_MAX = repr(math.nextafter(sys.float_info.max, 0.0))


def polygon(ring: list[tuple[float, float]]) -> str:
    return "POLYGON((" + ",".join(f"{x!r} {y!r}" for x, y in ring + ring[:1]) + "))"


def arc(radius: float, ts: list[float], quarter: int = 0) -> list[tuple[float, float]]:
    """Points of the circle of `radius` at tan(angle / 2) = t, turned by `quarter` right angles; IEEE
    arithmetic alone, so every host computes the same bits."""
    points = [(radius * ((1 - t * t) / (1 + t * t)), radius * ((2 * t) / (1 + t * t))) for t in ts]
    for _ in range(quarter % 4):
        points = [(-y, x) for x, y in points]
    return points


def c_ring(width: float, n: int, power: int = 0) -> str:
    """A C-shaped ring of radius 1 and `width` over about 6 radians, n vertices a side, scaled by
    2^power."""
    ts = [-14 + 28 * i / (n - 1) for i in range(n)]
    ring = arc(1 + width, ts) + arc(1.0, ts[::-1])
    return polygon([(math.ldexp(x, power), math.ldexp(y, power)) for x, y in ring])


def spiral(width: float, n: int, power: int = 0) -> str:
    """A band of `width` along a spiral of two turns from radius 1, a quarter of a unit wider each
    quarter turn, n vertices a quarter turn a side, scaled by 2^power."""
    inner, outer = [], []
    for quarter in range(8):
        for i in range(n):
            t = i / n
            radius = 1 + (quarter + t) / 4
            inner += arc(radius, [t], quarter)
            outer += arc(radius + width, [t], quarter)
    ring = outer + inner[::-1]
    return polygon([(math.ldexp(x, power), math.ldexp(y, power)) for x, y in ring])

CASES = [
    # A Polygon of zero area falls back to the length of its rings.
    ("degenerate-polygon", "POLYGON((0 0,2 0,2 0,0 0))"),
    ("degenerate-polygon-offset", "POLYGON((1e6 5e6,1000002 5e6,1000002 5e6,1e6 5e6))"),
    ("degenerate-polygon-diagonal", "POLYGON((0.5 0.25,4.5 8.25,2.5 4.25,0.5 0.25))"),
    ("degenerate-polygon-holed", "POLYGON((0 0,4 0,4 0,0 0),(1 0,1 3,1 3,1 0))"),
    # Collinear with exact vertex differences whose products round: the two
    # cross-product terms round to equal values, so the area is exactly 0.
    ("degenerate-polygon-rounded-products",
     "POLYGON((0 0,1.0000000000000002 1.0000000000000004,2.0000000000000004 2.000000000000001,0 0))"),
    # Every vertex identical: the mean of each ring's first vertex.
    ("identical-ring", "POLYGON((3 4,3 4,3 4,3 4))"),
    ("identical-rings", "POLYGON((3 4,3 4,3 4,3 4),(5 7,5 7,5 7,5 7))"),
    ("identical-parts", "MULTIPOLYGON(((1 1,1 1,1 1,1 1)),((2 3,2 3,2 3,2 3)),((6 -2,6 -2,6 -2,6 -2)))"),
    ("identical-offset", "POLYGON((500123.25 5000456.5,500123.25 5000456.5,500123.25 5000456.5,"
                         "500123.25 5000456.5))"),
    # A collinear part beside a part with area adds no area.
    ("collinear-part", "MULTIPOLYGON(((0 0,2 0,2 0,0 0)),((10 10,13 10,12 12,10 12,10 10)))"),
    # Orientation: shells add and holes subtract their absolute area.
    ("ccw-shell-cw-hole", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,2 5,3 5,3 2,2 2))"),
    ("cw-shell-cw-hole", "POLYGON((0 0,0 10,10 10,10 0,0 0),(2 2,2 5,3 5,3 2,2 2))"),
    ("ccw-shell-ccw-hole", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,3 2,3 5,2 5,2 2))"),
    ("cw-shell-ccw-hole", "POLYGON((0 0,0 10,10 10,10 0,0 0),(2 2,3 2,3 5,2 5,2 2))"),
    ("mixed-orientation-parts", "MULTIPOLYGON(((0 0,0 4,4 4,4 0,0 0),(1 1,2 1,2 3,1 3,1 1)),"
                                "((6 0,9 0,9 2,6 2,6 0),(7 0.5,7 1.5,8.5 1.5,8.5 0.5,7 0.5)))"),
    # A non-simple shell: lobes of opposite orientation and unequal area.
    ("bowtie", "POLYGON((0 0,4 4,4 0,0 4,0 0))"),
    ("bowtie-unequal", "POLYGON((0 0,6 6,6 0,0 2,0 0))"),
    # Large offsets: projected metres (extent 1 to 100 m) and degrees
    # (extent 1e-4).
    ("utm-multipolygon",
     "MULTIPOLYGON(((500012.37 5000045.81,500087.64 5000041.07,500093.12 5000102.95,"
     "500031.48 5000111.36,500012.37 5000045.81),(500040.11 5000060.27,500041.29 5000080.53,"
     "500060.74 5000079.02,500059.18 5000058.66,500040.11 5000060.27)),"
     "((500120.05 5000010.44,500121.17 5000010.52,500121.09 5000011.63,500120.02 5000011.49,"
     "500120.05 5000010.44)))"),
    ("utm-holes",
     "POLYGON((612345.678 4987654.321,612398.104 4987650.889,612401.553 4987699.012,"
     "612350.207 4987702.374,612345.678 4987654.321),(612360.1 4987665.2,612360.9 4987690.4,"
     "612385.3 4987689.8,612384.6 4987664.7,612360.1 4987665.2))"),
    ("degree-multipolygon",
     "MULTIPOLYGON(((-122.41942 37.77493,-122.41937 37.77494,-122.41935 37.77499,"
     "-122.41941 37.775,-122.41942 37.77493)),((-122.41921 37.77481,-122.41917 37.77482,"
     "-122.41918 37.77488,-122.41921 37.77481)))"),
    ("degree-line", "LINESTRING(-122.41942 37.77493,-122.41937 37.77494,-122.41935 37.77499)"),
    # Lines and points.
    ("zero-length-line", "LINESTRING(1 1,1 1)"),
    ("zero-length-lines", "MULTILINESTRING((0 0,0 0),(4 6,4 6))"),
    ("zero-length-beside-positive", "MULTILINESTRING((0 0,0 0),(1 1,3 1),(5 5,5 5,5 5))"),
    ("repeated-vertex-line", "LINESTRING(0 0,0 0,3 4,3 4,6 0)"),
    ("duplicate-points", "MULTIPOINT((0 0),(3 3),(3 3),(3 3),(1.5 -2))"),
    ("one-point", "MULTIPOINT((7.25 -1.5))"),
    # Rows whose reference centroid sums overflow while the exact centroid is
    # finite.
    ("overflow-points", "MULTIPOINT((1e308 0),(1e308 1))"),
    ("overflow-polygon", "POLYGON((-1e300 0,1e300 0,1e300 1,-1e300 1,-1e300 0))"),
    ("overflow-line", "LINESTRING(-1.5e308 0,1.5e308 2)"),
    # The length weight overflows while the moments about the first vertex
    # stay finite.
    ("overflow-length-weight", "MULTILINESTRING((0 0,0 1),(-9e307 0,9e307 0),(-9e307 1,9e307 1))"),
    # Points whose x sum overflows beside a y of 1e-300.
    ("overflow-tiny-axis", "MULTIPOINT((-1e308 1e-300),(1e308 1e-300))"),
    # An area that overflows, its y extent 608 orders of magnitude below its
    # x extent.
    ("overflow-small-axis-area", "POLYGON((0 0,1e308 0,1e308 1e-300,0 0))"),
    # The same sliver beside a zero-area part at y = 1e300.
    ("overflow-underflowing-axis",
     "MULTIPOLYGON(((0 1e300,1 1e300,2 1e300,0 1e300)),((0 0,1e308 0,1e308 1e-300,0 0)))"),
    # A ring of unit extents, then one whose area overflows.
    ("overflow-mixed-ring-scales", "MULTIPOLYGON(((0 0,1 0,1 1,0 0)),((0 0,1e308 0,1e308 1e300,0 0)))"),
    # The only positive length is subnormal beside positions that overflow.
    ("overflow-subnormal-length", "MULTILINESTRING((-1e308 0,-1e308 0),(1e308 0,1e308 5e-324))"),
    # Each lane's length sum is finite; their butterfly sum is not.
    ("overflow-lane-lengths", "MULTILINESTRING((0 0,0 1),(-5e307 0,5e307 0),(-5e307 1,5e307 1))"),
    # Each lane's x moment is finite; their butterfly sum is not, while the
    # count weight is.
    ("overflow-lane-moments", "MULTIPOINT((-1e308 0),(7e307 0),(7e307 0))"),
    # Each axis's difference overflows, and so does the length from halved
    # coordinates; the quartered ones keep it finite.
    ("overflow-diagonal-length", "LINESTRING(-1.7e308 -1.7e308,1.7e308 1.7e308)"),
    ("overflow-x-length", "LINESTRING(-1.7e308 0,1.7e308 0)"),
    ("overflow-y-length", "LINESTRING(0 -1.7e308,0 1.7e308)"),
    # A quartered length beside one that needs no scale: the two units meet.
    ("overflow-mixed-length-units",
     "MULTILINESTRING((-1.7e308 -1.7e308,1.7e308 1.7e308),(0 0,1e308 1e308))"),
    # The mean of two ends at the largest double rounds one unit past it in
    # the final ratio, on either axis and side; the same shape with each line
    # a point, as members and as the point mean of zero-length lines.
    ("overflow-endpoint-lines", f"MULTILINESTRING((0 0,0 0),({MAX} 0,{MAX} 0.2),({MAX} 0,{MAX} 1))"),
    ("overflow-endpoint-lines-west", f"MULTILINESTRING((0 0,0 0),(-{MAX} 0,-{MAX} 0.2),(-{MAX} 0,-{MAX} 1))"),
    ("overflow-endpoint-lines-north", f"MULTILINESTRING((0 0,0 0),(0 {MAX},0.2 {MAX}),(0 {MAX},1 {MAX}))"),
    ("overflow-endpoint-points", f"MULTIPOINT((0 0),({MAX} 0.2),({MAX} 1))"),
    ("overflow-endpoint-point-lines", f"MULTILINESTRING((0 0,0 0),({MAX} 0.2,{MAX} 0.2),({MAX} 1,{MAX} 1))"),
    # Triangles one ulp wide at the largest double, beside an empty-area part
    # at the origin: their centroid rounds to it.
    ("overflow-endpoint-polygons",
     f"MULTIPOLYGON(((0 0,0 0,0 0,0 0)),(({MAX} 0,{MAX} 0.2,{BELOW_MAX} 0,{MAX} 0)),"
     f"(({MAX} 0,{MAX} 1,{BELOW_MAX} 0,{MAX} 0)))"),
    # A hole that leaves its shell: the area-weighted centroid lies outside
    # the row, and beyond the binary64 range.
    ("overflow-hole-outside-row",
     "POLYGON((0 0,1e308 0,1e308 1,0 1,0 0),(1.2e308 0,1.2e308 0.9,1.7e308 0.9,1.7e308 0,1.2e308 0))"),
    ("overflow-hole-outside-range",
     "POLYGON((0 0,1e308 0,1e308 1,0 1,0 0),(0.7e308 0,0.7e308 0.9,1.7e308 0.9,1.7e308 0,0.7e308 0))"),
    # The cross products of a thin ring cancel to 1e-8 of their terms.
    ("thin-polygon", "POLYGON((0 0,1.1 1.3,2.2 2.60000001,0.77 0.9100000100000001,0 0))"),
    # The same ring across the origin, where its vertex differences round.
    ("thin-polygon-straddle", "POLYGON((-0.7 -0.9,0.4 0.4,1.5 1.70000001,0.07 0.01000001,-0.7 -0.9))"),
    # The same two rings scaled by 2^900, exactly: their areas overflow, so
    # the second pass's fans must keep the cancelling cross products' bits.
    ("overflow-thin-polygon", scaled(900, "POLYGON((0 0,1.1 1.3,2.2 2.60000001,0.77 0.9100000100000001,0 0))")),
    ("overflow-thin-polygon-straddle",
     scaled(900, "POLYGON((-0.7 -0.9,0.4 0.4,1.5 1.70000001,0.07 0.01000001,-0.7 -0.9))")),
    # A sliver whose vertices differ by 318 orders of magnitude, its fan's
    # products far below the extents' square.
    ("mixed-sliver", "POLYGON((0 0,1e308 1e308,1e-10 2e-10,0 0))"),
    # A triangle at 2^1000 whose third vertex lies 2^-1075 of its extent off
    # the line through the other two, and the same ring exactly collinear,
    # which falls back to its length.
    ("overflow-mixed-sliver", f"POLYGON((0 0,{2.0 ** 1000!r} {1.5 * 2.0 ** 1000!r},"
                              f"{2.0 ** -75!r} {1.5 * 2.0 ** -75 + 2.0 ** -127!r},0 0))"),
    ("overflow-mixed-collinear", f"POLYGON((0 0,{2.0 ** 1000!r} {1.5 * 2.0 ** 1000!r},"
                                 f"{2.0 ** -75!r} {1.5 * 2.0 ** -75!r},0 0))"),
    # A unit triangle with a subnormal vertex: its area and every fan
    # product are subnormal.
    ("subnormal-area", "POLYGON((0 0,1.1 1.3,1e-315 2e-315,0 0))"),
    # Thin simple C-shaped rings, 300 vertices a side: the fan's terms cancel
    # to the width.
    ("c-ring-1e-5", c_ring(1e-5, 300)),
    ("c-ring-1e-6", c_ring(1e-6, 300)),
    # The same ring as a second part, a unit from the row's first vertex: its
    # 3 A r term is of the ring's total, whose lane shares cancel.
    ("c-ring-second-part", "MULTIPOLYGON(((-1 -1,-0.999 -1,-1 -0.998,-1 -1)),(("
                           + c_ring(1e-6, 300)[len("POLYGON(("):-len("))")] + ")))"),
    # A ring that crosses itself, its lobes nearly cancelling: a divergence,
    # not held to the tolerance.
    ("bowtie-near-cancelling", "POLYGON((0 0,2 2,2 0,0 2.000001,0 0))"),
    # A ring that touches itself at a vertex, its two lobes of one
    # orientation: not simple either.
    ("self-touching", "POLYGON((0 0,4 0,2 2,4 4,0 4,2 2,0 0))"),
    # Simple rings: one with a repeated vertex, and one whose edges on x = 0
    # are collinear but do not meet.
    ("repeated-vertex", "POLYGON((0 0,4 0,4 0,4 4,0 4,0 0))"),
    ("collinear-edges", "POLYGON((0 0,2 0,2 3,0 3,0 2,1 2,1 1,0 1,0 0))"),
    # Squared segment lengths underflow; the lengths do not.
    ("tiny-lengths", "MULTILINESTRING((0 0,0 1e-200),(10 0,10 3e-200))"),
    # A mean of 345,461 points whose sum is not exact in binary64.
    ("long-point-mean", "repeat 345460 1.1 1.1"),
    # One ring of 100,000 segments: error growth with the vertex count.
    ("zigzag", "zigzag 100000 0 0"),
    ("zigzag-utm", f"zigzag 100000 {UTM[0]} {UTM[1]}"),
]


# The sweep's magnitude classes: each maps a template ordinate t in [-1, 1]
# to a coordinate.
CLASSES = {
    "unit": lambda t: t,
    "max": lambda t: t * sys.float_info.max,
    "big": lambda t: t * 2.0 ** 1000,
    "edge": lambda t: 1.5 * 2.0 ** 1023 + t * 2.0 ** 1015,
    "edge-west": lambda t: -1.5 * 2.0 ** 1023 + t * 2.0 ** 1015,
    "thin-offset": lambda t: 1e308 + t * 1e292,
    "small": lambda t: t * 1e-300,
    "subnormal": lambda t: t * 2.0 ** -1060,
}

# The sweep's shapes in sixteenths, (kind, parts): each part its sequences.
SHAPES = {
    "point": ("POINT", [[[(5, -9)]]]),
    "multipoint": ("MULTIPOINT", [[[(-16, -16)]], [[(16, 3)]], [[(7, 16)]], [[(16, 3)]]]),
    "line": ("LINESTRING", [[[(-16, -16), (16, -5), (3, 16)]]]),
    "multiline": ("MULTILINESTRING", [[[(-16, 16), (16, 16)]], [[(2, 2), (2, 2)]],
                                      [[(-16, -16), (9, -1), (16, -16)]]]),
    "polygon-holed": ("POLYGON", [[[(-16, -16), (16, -16), (16, 16), (-16, 16), (-16, -16)],
                                   [(-4, -4), (-4, 8), (6, 8), (6, -4), (-4, -4)]]]),
    "polygon-concave": ("POLYGON", [[[(-16, -16), (16, -8), (0, 0), (8, 16), (-16, 16), (-16, -16)]]]),
    "polygon-hole-outside": ("POLYGON", [[[(-16, -16), (0, -16), (0, 16), (-16, 16), (-16, -16)],
                                          [(4, -16), (4, 8), (16, 8), (16, -16), (4, -16)]]]),
    "multipolygon": ("MULTIPOLYGON", [[[(-16, -16), (-2, -16), (-9, 0), (-16, -16)]],
                                      [[(0, 0), (8, 0), (16, 0), (0, 0)]],
                                      [[(4, 4), (16, 4), (16, 16), (4, 16), (4, 4)]]]),
    "polygon-collinear": ("POLYGON", [[[(-16, -16), (0, 0), (16, 16), (-16, -16)]]]),
    "polygon-point": ("POLYGON", [[[(3, -7), (3, -7), (3, -7), (3, -7)]]]),
}


# Magnitudes that one ring mixes, largest first.
MAGNITUDES = {"top": 2.0 ** 1023, "big": 2.0 ** 1000, "mid": 2.0 ** 500, "unit": 1.0, "tiny": 2.0 ** -500,
              "small": 1e-300, "subnormal": 2.0 ** -1060}

# Rings whose vertices take magnitude a or b < a: a triangle, a sliver
# 2^-52 b off the line through its other vertices, that ring exactly
# collinear, and a dart with both magnitudes on each axis.
MIXED = {
    "triangle": lambda a, b: [(0.0, 0.0), (0.8125 * a, 0.9375 * a), (0.3125 * b, 0.6875 * b)],
    "sliver": lambda a, b: [(0.0, 0.0), (a, 1.5 * a), (b, 1.5 * b + b * 2.0 ** -52)],
    "collinear": lambda a, b: [(0.0, 0.0), (a, 1.5 * a), (b, 1.5 * b)],
    "dart": lambda a, b: [(-0.5 * a, -b), (0.75 * a, -0.5 * b), (0.5 * b, 0.25 * a), (-b, b)],
}


def sweep() -> list[tuple[str, str]]:
    """(name, WKT) of every shape at every pair of x and y classes, as drawn and with each
    template ordinate negated; each mixed ring at every pair of magnitudes, both signs; and thin
    simple C-shaped and spiral rings at four widths, at unit scale, at 2^1000 and at 2^-500."""
    cases = []
    for shape, (kind, parts) in SHAPES.items():
        for x_class, fx in CLASSES.items():
            for y_class, fy in CLASSES.items():
                for flip in (1, -1):
                    def sequence(vertices):
                        return "(" + ",".join(f"{fx(flip * x / 16)!r} {fy(flip * y / 16)!r}"
                                              for x, y in vertices) + ")"
                    if kind in ("POINT", "LINESTRING"):
                        body = sequence(parts[0][0])
                    elif kind == "POLYGON":
                        body = "(" + ",".join(sequence(ring) for ring in parts[0]) + ")"
                    elif kind == "MULTIPOLYGON":
                        body = "(" + ",".join("(" + ",".join(sequence(ring) for ring in part) + ")"
                                              for part in parts) + ")"
                    else:
                        body = "(" + ",".join(sequence(part[0]) for part in parts) + ")"
                    name = f"sweep-{shape}-{x_class}-{y_class}{'-flipped' if flip < 0 else ''}"
                    cases.append((name, f"{kind}{body}"))
    for (big, a), (small, b) in itertools.combinations(MAGNITUDES.items(), 2):
        for shape, ring in MIXED.items():
            for flip in (1, -1):
                name = f"sweep-mixed-{shape}-{big}-{small}{'-flipped' if flip < 0 else ''}"
                cases.append((name, polygon([(flip * x, flip * y) for x, y in ring(a, b)])))
    for width in (1e-3, 1e-6, 1e-9, 1e-12):
        for power in (0, 1000, -500):
            cases.append((f"sweep-c-ring-{width!r}-{power}", c_ring(width, 48, power)))
            cases.append((f"sweep-spiral-{width!r}-{power}", spiral(width, 12, power)))
    return cases


def binary64(value: Fraction) -> float:
    """`value` rounded once to binary64, the largest finite value of its sign past the range."""
    try:
        return float(value)
    except OverflowError:
        return sys.float_info.max if value > 0 else -sys.float_info.max


def zigzag(n: int, ox: float, oy: float) -> list[tuple[float, float]]:
    """The closed x-monotone ring of n + 1 vertices: an upper chain left to right, a lower chain
    right to left, in sixteenths, offset by (ox, oy). Every vertex is exact in binary64."""
    half = n // 2
    upper = [(i, 1000 + (i * i * 7) % 997) for i in range(half)]
    lower = [(i, -((i * 31 + 17) % 1009)) for i in reversed(range(half))]
    ring = upper + lower
    ring.append(ring[0])
    return [(ox + x / 16, oy + y / 16) for x, y in ring]


def as_wkt(text: str) -> str:
    if text.startswith("repeat "):
        _, n, x, y = text.split()
        return "MULTIPOINT((0 0)" + f",({float(x)!r} {float(y)!r})" * int(n) + ")"
    if not text.startswith("zigzag "):
        return text
    _, n, ox, oy = text.split()
    ring = ",".join(f"{x!r} {y!r}" for x, y in zigzag(int(n), float(ox), float(oy)))
    return f"POLYGON(({ring}))"


def parse(wkt: str) -> tuple[str, list[list[list[tuple[Fraction, Fraction]]]]]:
    """(type, parts): each part its sequences, each sequence its vertices as exact rationals of
    the binary64 coordinates."""
    kind, rest = re.match(r"\s*([A-Z]+)\s*(.*)$", wkt, re.S).groups()
    depth = {"POINT": 1, "LINESTRING": 1, "POLYGON": 2, "MULTIPOINT": 2, "MULTILINESTRING": 2,
             "MULTIPOLYGON": 3}[kind]

    def vertex(text: str) -> tuple[Fraction, Fraction]:
        x, y = text.split()
        return Fraction(float(x)), Fraction(float(y))

    def nested(text: str, level: int):
        text = text.strip()
        assert text.startswith("(") and text.endswith(")"), text
        inner = text[1:-1]
        if level == 1:
            return [vertex(item) for item in inner.split(",")]
        items, start, open_count = [], 0, 0
        for i, ch in enumerate(inner):
            open_count += ch == "("
            open_count -= ch == ")"
            if ch == "," and open_count == 0:
                items.append(inner[start:i])
                start = i + 1
        items.append(inner[start:])
        return [nested(item, level - 1) for item in items]

    body = nested(rest, depth)
    if kind == "POINT":
        parts = [[body]]
    elif kind == "LINESTRING":
        parts = [[body]]
    elif kind == "POLYGON":
        parts = [body]
    elif kind == "MULTIPOINT":
        parts = [[point] for point in body]
    elif kind == "MULTILINESTRING":
        parts = [[line] for line in body]
    else:
        parts = body
    return kind, parts


def exact_centroid(wkt: str) -> tuple[float, float]:
    kind, parts = parse(wkt)
    sequences = [sequence for part in parts for sequence in part]
    if kind in ("POLYGON", "MULTIPOLYGON"):
        area = mx = my = Fraction(0)
        for part in parts:
            for index, ring in enumerate(part):
                a = cx = cy = Fraction(0)
                for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
                    cross = x0 * y1 - x1 * y0
                    a += cross
                    cx += (x0 + x1) * cross
                    cy += (y0 + y1) * cross
                sign = (1 if a > 0 else -1) * (1 if index == 0 else -1)
                if a != 0:
                    area += sign * a
                    mx += sign * cx
                    my += sign * cy
        if area != 0:
            return binary64(mx / (3 * area)), binary64(my / (3 * area))
    if kind not in ("POINT", "MULTIPOINT"):
        context = decimal.Context(prec=80)
        total = sx = sy = decimal.Decimal(0)
        for sequence in sequences:
            for (x0, y0), (x1, y1) in zip(sequence, sequence[1:]):
                square = (x1 - x0) ** 2 + (y1 - y0) ** 2
                if square == 0:
                    continue
                length = context.sqrt(context.divide(decimal.Decimal(square.numerator),
                                                     decimal.Decimal(square.denominator)))
                mid_x = (x0 + x1) / 2
                mid_y = (y0 + y1) / 2
                total = context.add(total, length)
                sx = context.add(sx, context.multiply(length, context.divide(
                    decimal.Decimal(mid_x.numerator), decimal.Decimal(mid_x.denominator))))
                sy = context.add(sy, context.multiply(length, context.divide(
                    decimal.Decimal(mid_y.numerator), decimal.Decimal(mid_y.denominator))))
        if total != 0:
            return float(context.divide(sx, total)), float(context.divide(sy, total))
    firsts = [sequence[0] for sequence in sequences]
    return (float(sum(x for x, _ in firsts) / len(firsts)),
            float(sum(y for _, y in firsts) / len(firsts)))


def orientation(o: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    cross = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    return (cross > 0) - (cross < 0)


def on_segment(a: tuple[int, int], b: tuple[int, int], p: tuple[int, int]) -> bool:
    """Whether p, collinear with a and b, lies on the closed segment ab."""
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def simple(ring: list[tuple[Fraction, Fraction]]) -> bool:
    """Whether the closed ring is simple, exactly: no two edges that are not consecutive share a
    point, repeated consecutive vertices skipped. Two consecutive edges that fold back over each
    other also give a shared point of two edges that are not, or a ring of zero area. Edges sweep in
    x order, so an edge meets only the edges its x range overlaps."""
    points = ring[:-1]
    points = [p for k, p in enumerate(points) if p != points[k - 1]]
    common = max([1] + [v.denominator for p in points for v in p])
    points = [(int(x * common), int(y * common)) for x, y in points]
    m = len(points)
    edges = sorted((min(points[k][0], points[(k + 1) % m][0]), k) for k in range(m))
    for i, (_, k) in enumerate(edges):
        a, b = points[k], points[(k + 1) % m]
        for x0, j in edges[i + 1:]:
            if x0 > max(a[0], b[0]):
                break
            if j == (k + 1) % m or k == (j + 1) % m:
                continue
            c, d = points[j], points[(j + 1) % m]
            o1, o2, o3, o4 = orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)
            if (o1 * o2 < 0 and o3 * o4 < 0) or any(
                    o == 0 and on_segment(e, f, g)
                    for o, e, f, g in ((o1, a, b, c), (o2, a, b, d), (o3, c, d, a), (o4, c, d, b))):
                return False
    return True


def held(wkt: str) -> bool:
    """Whether CENTROID's tolerance holds the row: every ring of nonzero area is simple."""
    kind, parts = parse(wkt)
    if kind not in ("POLYGON", "MULTIPOLYGON"):
        return True
    return all(simple(ring) for part in parts for ring in part
               if sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:])) != 0)


def text(value: float) -> str:
    return repr(value) if math.isfinite(value) else str(value)


CAPTURE_SQL = """
WITH c(i, g) AS (VALUES {values}),
d AS (SELECT i, ST_Centroid(g) AS centroid FROM c)
SELECT i, encode(float8send(ST_X(centroid)), 'hex'), encode(float8send(ST_Y(centroid)), 'hex')
FROM d ORDER BY i;
"""
HEADER = "case\tgeometry\treference_x\treference_y\texact_x\texact_y\tsimple"


def stored() -> dict[str, tuple[str, str, str]]:
    """{name: (geometry, reference x, reference y)} of the fixture's lines that hold a reference answer."""
    lines = FIXTURE.read_text().splitlines() if FIXTURE.exists() else [HEADER]
    if lines[0] != HEADER:
        raise SystemExit(f"{FIXTURE.name}: unexpected header {lines[0]!r}")
    answers = {}
    for line in lines[1:]:
        name, case, x, y, *_ = line.split("\t")
        if x != "-":
            answers[name] = (case, x, y)
    return answers


def capture_sql() -> str:
    """The SQL that captured the stored reference answers, over the cases that have one."""
    answers = stored()
    return CAPTURE_SQL.format(values=",\n".join(
        f"({i}, {geometry(as_wkt(case))})"
        for i, case in enumerate(case for name, case in CASES if name in answers)))


def rows() -> list[str]:
    answers = stored()
    out = [HEADER]
    for name, case in CASES + sweep():
        stored_case, x, y = answers.get(name, (case, "-", "-"))
        if stored_case != case:
            raise SystemExit(f"{name}: the stored reference answer is of {stored_case!r}, not {case!r}")
        wkt = as_wkt(case)
        exact = exact_centroid(wkt)
        out.append("\t".join([name, case, x, y, text(exact[0]), text(exact[1]), str(held(wkt)).lower()]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("mode", choices=["generate", "check"])
    args = parser.parse_args()
    fixtures = {FIXTURE: CASES + sweep()}
    if args.mode == "check":
        return check(MANIFEST, GENERATOR, fixtures, capture_sql, GEOMETRY_FIXTURE_FILES)
    identity = json.loads(MANIFEST.read_text())["reference"]
    capture = capture_sql()
    FIXTURE.write_text("\n".join(rows()) + "\n", encoding="utf-8")
    MANIFEST.write_bytes(oracle_manifest.seal(DIRECTORY, {**rendered_fields(GENERATOR, fixtures), "reference": identity},
                                              [FIXTURE.name], capture=capture))
    return 0


if __name__ == "__main__":
    sys.exit(main())
