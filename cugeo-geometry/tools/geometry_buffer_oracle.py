#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check captured cugeo-geometry-cuda buffer, union and overlay fixtures.

Owns buffer-*.tsv, region-union-oracle.tsv, region-overlay-oracle.tsv and
scalar-unary-union-*.tsv under backends/cuda/tests/geometry/fixtures.
Answers are pinned SQL spatial extension 3.6.4 / linked geometry library 3.14.1
captures: little-endian WKB hex and round-trip binary64 text. Ringless inputs
use WKT because ST_AsBinary drops all-EMPTY Multi members. Curve-only cases
have raw offset rings needing no union; other cases exercise union.
A REFERENCE_DEFECTS row stores the direction-reversed buffer, which disagrees
with the reference's own answer on its probe (contracts/geometry-functions.md BUFFER).
Comparisons use BUFFER tolerance. Non-finite captures retain SQLSTATE/message.
buffer-snap-oracle.tsv also holds each row's model_area and model_boundary from
tools/buffer_area_model.py (the input moved to the origin), which snap-model writes
(resealing the manifest) and check recomputes. check and scalar-check are offline.

    uv run python tools/geometry_buffer_oracle.py check
    uv run python tools/geometry_buffer_oracle.py scalar-check
    uv run python tools/geometry_buffer_oracle.py snap-model

"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "backends/cuda/tests/geometry/fixtures"
BUFFER_FIXTURE = FIXTURES / "buffer-oracle.tsv"
MAX_QUAD_FIXTURE = FIXTURES / "buffer-max-quad-oracle.tsv"
UNION_FIXTURE = FIXTURES / "region-union-oracle.tsv"
OVERLAY_FIXTURE = FIXTURES / "region-overlay-oracle.tsv"
SNAP_FIXTURE = FIXTURES / "buffer-snap-oracle.tsv"
RINGLESS_FIXTURE = FIXTURES / "buffer-ringless-oracle.tsv"
NONFINITE_FIXTURE = FIXTURES / "buffer-nonfinite-oracle.tsv"
SCALAR_FIXTURE = FIXTURES / "scalar-unary-union-oracle.tsv"
SCALAR_SUPPLEMENT_FIXTURE = FIXTURES / "scalar-unary-union-supplement.tsv"
SCALAR_DIVERGENCE_FIXTURE = FIXTURES / "scalar-unary-union-divergences.tsv"
MANIFEST = FIXTURES / "buffer-oracle-manifest.json"
SCALAR_MANIFEST = FIXTURES / "scalar-unary-union-manifest.json"
GENERATOR = "tools/geometry_buffer_oracle.py"
sys.path.insert(0, str(ROOT / "tools"))
from geometry_empty_members_oracle import CASES as EMPTY_MEMBER_CASES  # noqa: E402
from geometry_unary_union_cases import CASES as SCALAR_SUPPLEMENT_CASES, STR_TIE_DIVERGENCES  # noqa: E402
from oracle_support import GEOMETRY_FIXTURE_FILES, check, members_sql, outcomes_sql, rendered_fields  # noqa: E402
import buffer_area_model  # noqa: E402
import oracle_manifest  # noqa: E402


def ring(points: list[tuple[float, float]]) -> str:
    closed = points + [points[0]]
    return "(" + ",".join(f"{x!r} {y!r}" for x, y in closed) + ")"


def box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def polygon(*rings: list[tuple[float, float]]) -> str:
    return "POLYGON(" + ",".join(ring(r) for r in rings) + ")"


def star(rng: random.Random, cx: float, cy: float, radius: float, n: int,
         spread: float) -> list[tuple[float, float]]:
    points = []
    for i in range(n):
        angle = 2.0 * math.pi * i / n
        r = radius * (1.0 - spread * rng.random())
        points.append((round(cx + r * math.cos(angle), 6), round(cy + r * math.sin(angle), 6)))
    return points


def walk(rng: random.Random, n: int, step: float, turn: float) -> list[tuple[float, float]]:
    x, y, heading = 0.0, 0.0, 0.0
    points = [(x, y)]
    for _ in range(n - 1):
        heading += rng.uniform(-turn, turn)
        x += step * math.cos(heading) * rng.uniform(0.3, 1.0)
        y += step * math.sin(heading) * rng.uniform(0.3, 1.0)
        points.append((round(x, 6), round(y, 6)))
    return points


def line(points: list[tuple[float, float]]) -> str:
    return "LINESTRING(" + ",".join(f"{x!r} {y!r}" for x, y in points) + ")"


# The largest quadrant segment count of the corpus. A buffer at it holds arcs the vertex filter
# thins to about 2 pi / 1e-4 points per turn (some 2 MB of WKB hex per row), so its rows have a
# fixture of their own and neither fixture reaches the repository's 5 MiB file limit.
MAX_QUAD = 65536


def buffer_cases(max_quad: bool) -> list[tuple[str, str, str, float, int | None]]:
    """The buffer cases at quadrant segments MAX_QUAD (`max_quad`) or at any other count."""
    return [case for case in _buffer_cases() if (case[4] == MAX_QUAD) == max_quad]


# (name, kind, wkt, distance, quad_segs or None)
def _buffer_cases() -> list[tuple[str, str, str, float, int | None]]:
    square = polygon(box(0, 0, 10, 10))
    square_ccw = polygon(list(reversed(box(0, 0, 10, 10))))
    triangle = "POLYGON((0 0,4 0,1 3,0 0))"
    hexagon = polygon([(round(2 * math.cos(k * math.pi / 3), 12),
                        round(2 * math.sin(k * math.pi / 3), 12)) for k in range(6)])
    ell = polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)])
    holed = polygon(box(0, 0, 10, 10), list(reversed(box(4, 4, 6, 6))))
    utm = polygon([(500000.25 + x, 4649776.5 + y) for x, y in box(0, 0, 30, 20)])
    cases = [
        ("point", "curve", "POINT(0 0)", 1.0, None),
        ("point-offset", "curve", "POINT(1.5 -2.25)", 0.001, None),
        ("point-huge-coords", "curve", "POINT(1000000.125 2000000.5)", 10.0, None),
        ("point-tiny-distance", "curve", "POINT(3 4)", 1e-9, None),
        ("point-quad2", "curve", "POINT(-7 11)", 2.5, 2),
        ("point-quad3", "curve", "POINT(0.1 0.2)", 0.3, 3),
        ("point-quad16", "curve", "POINT(5 5)", 1.0, 16),
        ("point-negative", "curve", "POINT(1 1)", -1.0, None),
        ("point-zero", "curve", "POINT(1 1)", 0.0, None),
        ("point-empty", "curve", "POINT EMPTY", 1.0, None),
        ("square-out", "curve", square, 1.0, None),
        ("square-ccw-out", "curve", square_ccw, 1.0, None),
        ("square-in", "curve", square_ccw, -1.0, None),
        ("square-tiny-out", "curve", square, 0.001, None),
        ("square-huge-out", "curve", square, 1.0e6, None),
        ("square-thin-in", "curve", square, -4.9, None),
        ("square-eroded", "curve", square, -5.5, None),
        ("square-zero", "curve", square_ccw, 0.0, None),
        ("square-quad1", "curve", square, 2.0, 1),
        ("triangle-out", "curve", triangle, 0.5, None),
        ("triangle-in", "curve", triangle, -0.1, None),
        ("triangle-eroded", "curve", triangle, -1.0, None),
        ("hexagon-out", "curve", hexagon, 0.5, None),
        ("hexagon-in", "curve", hexagon, -0.25, None),
        ("ell-out", "curve", ell, 0.5, None),
        ("ell-in", "curve", ell, -0.5, None),
        ("holed-out", "curve", holed, 0.9, None),
        ("holed-in", "curve", holed, -1.0, None),
        ("holed-hole-eroded", "curve", holed, 1.5, None),
        ("utm-out", "curve", utm, 0.5, None),
        ("utm-in", "curve", utm, -2.0, None),
        ("multipolygon-apart", "curve",
         "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((10 0,11 0,11 1,10 1,10 0)))", 0.5, None),
        ("multipoint-apart", "curve", "MULTIPOINT((0 0),(10 10))", 1.0, None),
        ("line-straight", "curve", "LINESTRING(0 0,10 0)", 1.0, None),
        ("line-diagonal", "curve", "LINESTRING(-3 -4,3 4)", 0.25, None),
        ("line-right-angle", "curve", "LINESTRING(0 0,10 0,10 10)", 1.0, None),
        ("line-shallow", "curve", "LINESTRING(0 0,5 0.2,10 0,15 0.3)", 1.0, None),
        ("line-repeated", "curve", "LINESTRING(0 0,0 0,5 0,5 0,5 5)", 0.5, None),
        ("line-collapsed", "curve", "LINESTRING(2 3,2 3)", 1.0, None),
        ("line-negative", "curve", "LINESTRING(0 0,10 0)", -1.0, None),
        ("line-closed", "curve", "LINESTRING(0 0,10 0,10 10,0 10,0 0)", 1.0, None),
        ("line-closed-ccw", "curve", "LINESTRING(0 0,0 10,10 10,10 0,0 0)", 2.0, None),
        ("line-quad4", "curve", "LINESTRING(0 0,4 1,8 0)", 0.5, 4),
        ("line-sharp", "union", "LINESTRING(0 0,10 0,0 1)", 1.0, None),
        ("line-zigzag", "union", "LINESTRING(0 0,1 1,2 0,3 1,4 0,5 1)", 0.4, None),
        ("line-self-cross", "union", "LINESTRING(0 0,10 10,10 0,0 10)", 0.5, None),
        ("line-closed-filled", "union", "LINESTRING(0 0,10 0,10 10,0 10,0 0)", 6.0, None),
        ("line-spike", "union", "LINESTRING(0 0,10 0,5 0,5 5)", 0.5, None),
        ("multiline-cross", "union", "MULTILINESTRING((0 0,10 0),(5 -5,5 5))", 1.0, None),
        ("multipoint-merge", "union", "MULTIPOINT((0 0),(1 0),(0.5 0.8))", 0.75, None),
        ("multipolygon-merge", "union",
         "MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((3 0,5 0,5 2,3 2,3 0)))", 0.75, None),
        ("notch-out", "union", "POLYGON((0 0,10 0,10 10,6 10,6 2,4 2,4 10,0 10,0 0))", 1.5, None),
        ("notch-in", "union", "POLYGON((0 0,10 0,10 10,6 10,6 2,4 2,4 10,0 10,0 0))", -1.5, None),
        ("holed-merge-in", "union",
         polygon(box(0, 0, 10, 10), list(reversed(box(2, 2, 4, 8))),
                 list(reversed(box(5, 2, 8, 8)))), -0.75, None),
        ("polygon-touching-holes", "union",
         "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,5 2,5 5,2 5,2 2),(5 5,8 5,8 8,5 8,5 5))",
         0.2, None),
        # A shell inside another's hole, itself holed: each free hole goes to
        # the smallest shell containing it.
        ("nested-islands", "union",
         "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0),(2 2,2 8,8 8,8 2,2 2)),((3 3,7 3,7 7,3 7,3 3),(4 4,4 6,6 6,6 4,4 4)))", 0.1, None),
        # Closed lines are buffered as ring sides: the inner side only when
        # the distance does not erode it (the box, or a triangle's incircle)
        # and its curve is not inverted (rings under 9 points); orientation
        # is the signed area's. Both orientations, a distance exactly half
        # the width, repeated points, a thin ring whose box does not erode,
        # self-touching and self-crossing rings, a negative distance.
        ("line-closed-ccw-filled", "curve", "LINESTRING(0 0,0 10,10 10,10 0,0 0)", 6.0, None),
        ("line-closed-half-width", "union", "LINESTRING(0 0,10 0,10 10,0 10,0 0)", 5.0, None),
        ("line-closed-nearly-filled", "union", "LINESTRING(0 0,10 0,10 10,0 10,0 0)", 4.9,
         None),
        ("line-closed-triangle-cw", "union", "LINESTRING(0 0,1 3,4 0,0 0)", 0.3, None),
        ("line-closed-triangle-ccw", "union", "LINESTRING(0 0,4 0,1 3,0 0)", 1.0, None),
        ("line-closed-triangle-repeated", "union", "LINESTRING(0 0,0 0,4 0,1 3,1 3,0 0)", 1.0,
         None),
        ("line-closed-thin-diagonal", "curve", "LINESTRING(0 0,10 10,9 11,-1 1,0 0)", 1.0, None),
        ("line-closed-thin-diagonal-ccw", "curve", "LINESTRING(0 0,-1 1,9 11,10 10,0 0)", 1.0,
         None),
        ("line-closed-thin-diagonal-open", "union", "LINESTRING(0 0,10 10,9 11,-1 1,0 0)", 0.5,
         None),
        ("line-closed-pinched", "union", "LINESTRING(0 0,10 0,5 5,10 10,0 10,5 5,0 0)", 1.0, None),
        ("line-closed-pinched-filled", "union", "LINESTRING(0 0,10 0,5 5,10 10,0 10,5 5,0 0)",
         3.0, None),
        ("line-closed-figure8", "union", "LINESTRING(0 0,10 10,10 0,0 10,0 0)", 1.0, None),
        ("line-closed-figure8-filled", "union", "LINESTRING(0 0,10 10,10 0,0 10,0 0)", 6.0, None),
        ("line-closed-hexagon", "union",
         "LINESTRING(2 0,1 1.7320508,-1 1.7320508,-2 0,-1 -1.7320508,1 -1.7320508,2 0)", 1.5,
         None),
        ("line-closed-star", "union",
         "LINESTRING(0 10,2 3,9 3,3 -1,6 -8,0 -4,-6 -8,-3 -1,-9 3,-2 3,0 10)", 2.0, None),
        ("line-closed-negative", "curve", "LINESTRING(0 0,10 0,10 10,0 10,0 0)", -1.0, None),
        ("multiline-closed-and-open", "union", "MULTILINESTRING((0 0,10 0,10 10,0 10,0 0),(20 0,30 0))",
         6.0, None),
        # Polygon rings use the same orientation and inverted-curve rules.
        ("thin-diagonal-in", "union", "POLYGON((0 0,10 10,9 11,-1 1,0 0))", -0.6, None),
        ("bowtie-out", "union", "POLYGON((0 0,10 10,10 0,0 10,0 0))", 1.0, None),
        ("bowtie-in", "union", "POLYGON((0 0,10 10,10 0,0 10,0 0))", -0.5, None),
    ]
    rng = random.Random(20261004)
    for k in range(24):
        n = rng.randint(5, 40)
        spread = rng.choice([0.0, 0.2, 0.6])
        shape = star(rng, rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(1, 20), n,
                     spread)
        radius = max(math.hypot(x - shape[0][0], y - shape[0][1]) for x, y in shape)
        d = round(rng.choice([1, -1]) * rng.uniform(0.001, 0.4) * radius, 6)
        quad = rng.choice([None, None, 2, 5])
        kind = "curve" if spread == 0.0 and d > 0 else "union"
        cases.append((f"random-star-{k}", kind, polygon(shape), d, quad))
    for k in range(16):
        n = rng.randint(2, 30)
        points = walk(rng, n, rng.uniform(0.5, 5.0), rng.choice([0.2, 1.0, 3.0]))
        d = round(rng.uniform(0.01, 2.0), 6)
        cases.append((f"random-walk-{k}", "union", line(points), d, rng.choice([None, 3])))
    return cases + curve_cases()


def circle(cx: float, cy: float, radius: float, n: int) -> list[tuple[float, float]]:
    return [(cx + radius * math.cos(2 * math.pi * k / n), cy + radius * math.sin(2 * math.pi * k / n))
            for k in range(n)]


def turning(start: tuple[float, float], heading: float, length: float,
            turns: list[float]) -> list[tuple[float, float]]:
    """A path of len(turns) + 1 segments of `length` from `start`, turning by
    each of `turns` (degrees, counterclockwise positive) between them."""
    points = [start]
    for turn in [0.0] + turns:
        heading += math.radians(turn)
        x, y = points[-1]
        points.append((x + length * math.cos(heading), y + length * math.sin(heading)))
    return points


# Right-side reversals: the reference's buffer misses the region within the
# distance of the reversal's tip unless the ring runs the other way. Each
# row's expected output is the reference's buffer of the reversed input; the
# probe lies within the distance of the tip (d > 0: the buffer covers it) or
# of a crack's end (d < 0: the buffer leaves it out).
REFERENCE_DEFECTS = {
    "spike-ccw-out": (-5.5, 5.0),
    "crack-cw-in": (4.5, 5.0),
    "hole-spike-cw-out": (10.5, 10.0),
    "hole-crack-ccw-in": (1.5, 10.0),
}


def curve_cases() -> list[tuple[str, str, str, float, int | None]]:
    """Cases of the offset-curve rules: quadrant segment counts up to 65536
    (the vertex filter thins arcs above 15707), dense rings the input
    simplifier deletes from over many rounds, vertices closer than the vertex
    filter's distance, turns too slight for a join, collinear runs,
    reversals on either side, rings that erode or invert, and coordinates
    whose resolution is coarser than the filter's distance."""
    square = polygon(box(0, 0, 10, 10))
    ell = polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)])
    thin = "POLYGON((0 0,10 10,9 11,-1 1,0 0))"
    pentagon = "POLYGON((0 0,3 0,4 2,1.5 3.5,-1 2,0 0))"
    dense = circle(0.0, 0.0, 1.0, 1000)
    utm = polygon([(500000.25 + x, 4649776.5 + y) for x, y in box(0, 0, 30, 20)])
    wiggle = [(k * 5e-5, 1e-6 * (k % 2)) for k in range(200)]
    arc = [(10.0 * math.sin(k * 5e-6), 10.0 - 10.0 * math.cos(k * 5e-6)) for k in range(200)]
    slight = turning((0.0, 0.0), 0.0, 10.0, [0.01, -0.03, 0.05, -0.1, 0.02, 0.2])
    bent = [(0.0, 0.0), (40.0, 0.0)] + turning((40.0, 10.0), math.pi, 10.0,
                                               [0.01, -0.05, 0.03])[:-1] + [(0.0, 10.0)]
    return [
        ("point-quad30", "curve", "POINT(2 -1)", 0.5, 30),
        ("point-quad1000", "curve", "POINT(-3 4)", 2.0, 1000),
        ("point-quad20000", "curve", "POINT(1 1)", 1.0, 20000),
        ("point-quad65536", "curve", "POINT(0.5 -0.25)", 0.75, 65536),
        ("line-quad30", "curve", "LINESTRING(0 0,10 0,10 10)", 1.0, 30),
        ("line-quad1000", "curve", "LINESTRING(0 0,4 1,8 0)", 0.5, 1000),
        ("line-quad65536", "curve", "LINESTRING(0 0,10 0)", 1.0, 65536),
        ("ell-out-quad30", "curve", ell, 0.5, 30),
        ("ell-out-quad1000", "curve", ell, 0.5, 1000),
        ("square-out-quad20000", "curve", square, 1.0, 20000),
        ("ell-in-quad65536", "curve", ell, -0.5, 65536),
        ("dense-circle-out", "curve", polygon(dense), 0.5, None),
        ("dense-circle-in", "curve", polygon(dense), -0.5, None),
        ("dense-circle-hole-out", "curve",
         polygon(box(-3, -3, 3, 3), list(reversed(dense))), 0.5, None),
        ("line-below-filter-arc", "curve", line(arc), 1.0, None),
        ("line-below-filter-wiggle", "union", line(wiggle), 1.0, None),
        ("line-slight-turns", "curve", line(slight), 1.0, None),
        ("slight-turns-out", "curve", polygon(bent), 1.0, None),
        ("slight-turns-in", "curve", polygon(bent), -1.0, None),
        ("square-midpoints-out", "curve",
         polygon([(0, 0), (5, 0), (10, 0), (10, 5), (10, 10), (5, 10), (0, 10), (0, 5)]), 1.0,
         None),
        ("square-midpoints-in", "curve",
         polygon([(0, 0), (5, 0), (10, 0), (10, 5), (10, 10), (5, 10), (0, 10), (0, 5)]), -1.0,
         None),
        ("spike-ccw-out", "union", "POLYGON((0 0,10 0,10 10,0 10,0 5,-5 5,0 5,0 0))", 1.0, None),
        ("spike-cw-out", "union", "POLYGON((0 0,0 5,-5 5,0 5,0 10,10 10,10 0,0 0))", 1.0, None),
        ("crack-cw-in", "union", "POLYGON((0 0,0 5,5 5,0 5,0 10,10 10,10 0,0 0))", -1.0, None),
        ("hole-spike-cw-out", "union",
         "POLYGON((0 0,20 0,20 20,0 20,0 0),(5 5,5 10,10 10,5 10,5 15,15 15,15 5,5 5))", 1.0, None),
        ("hole-crack-ccw-in", "union",
         "POLYGON((0 0,20 0,20 20,0 20,0 0),(5 5,15 5,15 15,5 15,5 10,2 10,5 10,5 5))", -1.0,
         None),
        ("line-closed-spike", "union", "LINESTRING(0 0,10 0,10 10,0 10,0 5,-5 5,0 5,0 0)", 1.0,
         None),
        ("triangle-repeated-in", "curve", "POLYGON((0 0,4 0,4 0,1 3,0 0))", -1.2, None),
        ("triangle-repeated-shrunk", "curve", "POLYGON((0 0,4 0,4 0,1 3,0 0))", -0.5, None),
        ("line-closed-aba", "union", "LINESTRING(0 0,5 0,0 0)", 1.0, None),
        ("polygon-aba", "curve", "POLYGON((0 0,5 0,0 0,0 0))", 1.0, None),
        ("utm-tiny-out", "curve", utm, 1e-6, None),
        ("utm-tiny-point", "curve", "POINT(500000.25 4649776.5)", 1e-6, None),
        ("thin-diagonal-inverted-quad4", "curve", thin, -0.8, 4),
        ("thin-diagonal-inverted-quad16", "curve", thin, -0.8, 16),
        ("thin-diagonal-nearly-quad4", "curve", thin, -0.7, 4),
        ("thin-diagonal-nearly-quad16", "curve", thin, -0.7, 16),
        ("pentagon-in-quad4", "curve", pentagon, -1.2, 4),
        ("pentagon-in-quad16", "curve", pentagon, -1.2, 16),
        ("pentagon-inverted-quad4", "union", pentagon, -1.6, 4),
        ("pentagon-inverted-quad16", "union", pentagon, -1.6, 16),
    ]


def nonfinite_cases() -> list[tuple[str, list[tuple[float, float]], bool, float]]:
    """(name, points, polygon, distance): rows with a NaN or infinite ordinate."""
    nan, inf = math.nan, math.inf
    return [
        ("line-nan-x", [(0.0, 0.0), (nan, 1.0), (2.0, 2.0)], False, 1.0),
        ("line-nan-first", [(nan, nan), (1.0, 0.0), (2.0, 2.0)], False, 0.5),
        ("line-inf-y", [(0.0, 0.0), (1.0, inf), (2.0, 2.0)], False, 1.0),
        ("line-negative-inf", [(0.0, 0.0), (-inf, 1.0)], False, 1.0),
        ("polygon-nan", [(0.0, 0.0), (4.0, 0.0), (nan, 3.0), (0.0, 0.0)], True, 1.0),
        ("polygon-inf", [(0.0, 0.0), (4.0, 0.0), (4.0, inf), (0.0, 4.0), (0.0, 0.0)], True, -0.5),
        ("polygon-nan-closure", [(nan, 0.0), (4.0, 0.0), (4.0, 4.0), (nan, 0.0)], True, 1.0),
    ]


def nonfinite_wkb(points: list[tuple[float, float]], is_polygon: bool) -> str:
    body = struct.pack("<I", len(points)) + b"".join(struct.pack("<dd", x, y) for x, y in points)
    if is_polygon:
        return (struct.pack("<BII", 1, 3, 1) + body).hex()
    return (struct.pack("<BI", 1, 2) + body).hex()


def nonfinite_expressions() -> list[str]:
    return [f"ST_AsText(ST_Buffer(ST_GeomFromWKB(decode({quote(nonfinite_wkb(points, poly))}, "
            f"'hex')), {d!r}::float8))" for _, points, poly, d in nonfinite_cases()]


def union_cases() -> list[tuple[str, str]]:
    cases = [
        ("two-squares", "MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((1 1,3 1,3 3,1 3,1 1)))"),
        ("shared-edge", "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((1 0,2 0,2 1,1 1,1 0)))"),
        ("partial-shared-edge",
         "MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((2 1,4 1,4 3,2 3,2 1)))"),
        ("corner-touch", "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((1 1,2 1,2 2,1 2,1 1)))"),
        ("contained", "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)),((2 2,3 2,3 3,2 3,2 2)))"),
        ("ring-of-four",
         "MULTIPOLYGON(((0 0,3 0,3 1,0 1,0 0)),((2 0,3 0,3 3,2 3,2 0)),"
         "((0 2,3 2,3 3,0 3,0 2)),((0 0,1 0,1 3,0 3,0 0)))"),
        ("holed-overlap",
         "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0),(3 3,3 7,7 7,7 3,3 3)),"
         "((4 4,6 4,6 6,4 6,4 4)))"),
        ("cross", "MULTIPOLYGON(((0 4,10 4,10 6,0 6,0 4)),((4 0,6 0,6 10,4 10,4 0)))"),
        ("identical", "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((0 0,1 0,1 1,0 1,0 0)))"),
        ("disjoint", "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((5 5,6 5,6 6,5 6,5 5)))"),
        ("nested-islands",
         "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0),(2 2,2 8,8 8,8 2,2 2)),((3 3,7 3,7 7,3 7,3 3),(4 4,4 6,6 6,6 4,4 4)))"),
    ]
    rng = random.Random(41)
    for k in range(12):
        shapes = []
        for _ in range(rng.randint(2, 6)):
            shapes.append(star(rng, rng.uniform(0, 20), rng.uniform(0, 20), rng.uniform(2, 8),
                               rng.randint(3, 24), rng.choice([0.0, 0.5])))
        wkt = "MULTIPOLYGON(" + ",".join("(" + ring(s) + ")" for s in shapes) + ")"
        cases.append((f"random-stars-{k}", wkt))
    return cases


def scalar_cases() -> list[tuple[str, str, int]]:
    square = "((0 0,4 0,4 4,0 4,0 0))"
    reverse = "((0 0,0 4,4 4,4 0,0 0))"
    other = "((8 0,10 0,10 2,8 2,8 0))"
    hole = "((0 0,6 0,6 6,0 6,0 0),(2 2,2 4,4 4,4 2,2 2))"
    repeated = "((0 0,4 0,4 0,4 4,0 4,0 0,0 0))"
    return [
        ("null", "NULL", 0),
        ("polygon-empty", "POLYGON EMPTY", 0),
        ("multipolygon-empty", "MULTIPOLYGON EMPTY", 0),
        ("ringless-two", "MULTIPOLYGON(EMPTY,EMPTY)", 0),
        ("ringless-three", "MULTIPOLYGON(EMPTY,EMPTY,EMPTY)", 0),
        ("empty-first", f"MULTIPOLYGON(EMPTY,{square},{other})", 0),
        ("empty-between", f"MULTIPOLYGON({square},EMPTY,{other})", 0),
        ("empty-last", f"MULTIPOLYGON({square},{other},EMPTY)", 0),
        ("polygon-ccw", f"POLYGON{square}", 0),
        ("polygon-cw", f"POLYGON{reverse}", 0),
        ("polygon-hole", f"POLYGON{hole}", 0),
        ("polygon-hole-reversed", "POLYGON((0 0,0 6,6 6,6 0,0 0),(2 2,4 2,4 4,2 4,2 2))", 0),
        ("polygon-repeated", f"POLYGON{repeated}", 0),
        ("singleton-ccw", f"MULTIPOLYGON({square})", 0),
        ("singleton-cw", f"MULTIPOLYGON({reverse})", 0),
        ("singleton-hole", f"MULTIPOLYGON({hole})", 0),
        ("singleton-repeated", f"MULTIPOLYGON({repeated})", 0),
        ("members-forward", f"MULTIPOLYGON({square},{other})", 0),
        ("members-reverse", f"MULTIPOLYGON({other},{square})", 0),
        ("duplicate", f"MULTIPOLYGON({square},{square})", 0),
        ("srid-4326", f"MULTIPOLYGON({square})", 4326),
        ("xyz", "POLYGON Z ((0 0 10,4 0 11,4 4 12,0 4 13,0 0 10))", 0),
        ("xym", "MULTIPOLYGON M (((0 0 20,4 0 21,4 4 22,0 4 23,0 0 20)))", 0),
        ("xyzm", "POLYGON ZM ((0 0 10 20,4 0 11 21,4 4 12 22,0 4 13 23,0 0 10 20))", 0),
    ]


SCALAR_FIELDS = ("name", "input_wkt", "input_srid", "input_wkb", "disposition", "sqlstate",
                 "error_message_hex",
                 "output_wkb", "output_type", "output_null", "output_empty", "output_srid",
                 "output_zm", "output_members", "output_member_sequences",
                 "input_sha256", "record_sha256")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def areal_wkb(value: str) -> dict:
    data = bytes.fromhex(value)

    def geometry(at: int, parent: tuple[int, bool, bool] | None = None) -> tuple[int, dict]:
        if at + 5 > len(data) or data[at] not in (0, 1):
            raise ValueError("truncated or malformed EWKB header")
        order = "<" if data[at] == 1 else ">"
        kind = struct.unpack_from(order + "I", data, at + 1)[0]
        family = kind & 0xff
        z, m = bool(kind & 0x80000000), bool(kind & 0x40000000)
        if kind & ~0xe00000ff or family not in (3, 6, 7):
            raise ValueError("unexpected EWKB type")
        if parent is not None and ((parent[0] == 6 and family != 3) or
                                   (parent[0] == 7 and family not in (3, 6, 7)) or
                                   (z, m) != parent[1:]):
            raise ValueError("EWKB child family or axes differ")
        dimensions = 2 + z + m
        at += 5
        srid = 0
        if kind & 0x20000000:
            if at + 4 > len(data):
                raise ValueError("truncated EWKB SRID")
            srid = struct.unpack_from(order + "I", data, at)[0]
            at += 4
        if at + 4 > len(data):
            raise ValueError("truncated EWKB count")
        count = struct.unpack_from(order + "I", data, at)[0]
        at += 4
        parts = []
        flat = []
        if family == 3:
            if count > (len(data) - at) // 4:
                raise ValueError("truncated EWKB rings")
            for _ in range(count):
                if at + 4 > len(data):
                    raise ValueError("truncated EWKB ring")
                points = struct.unpack_from(order + "I", data, at)[0]
                at += 4
                if points > (len(data) - at) // (dimensions * 8):
                    raise ValueError("truncated EWKB coordinates")
                ring = []
                for _ in range(points):
                    point = " ".join(repr(n) for n in struct.unpack_from(
                        order + "d" * dimensions, data, at))
                    ring.append(point)
                    flat.append(point)
                    at += dimensions * 8
                parts.append(",".join(ring))
            empty = not any(parts)
            sequence = ";".join(parts) if not empty else "EMPTY"
            members_count = 0 if empty else 1
        elif family in (6, 7):
            if count > (len(data) - at) // 9:
                raise ValueError("truncated EWKB members")
            for _ in range(count):
                at, child = geometry(at, (family, z, m))
                parts.append(child)
                flat.extend(child["flat"])
            empty = all(child["empty"] for child in parts)
            sequence = "|".join("EMPTY" if child["empty"] else
                                child["sequence"] if family == 6 or child["family"] == 3 else
                                ",".join(child["flat"]) for child in parts) or "-"
            members_count = count if family == 6 or not empty else 0
        return at, {"family": family, "srid": srid, "zm": 2 * z + m,
                    "empty": empty, "members": members_count,
                    "sequence": "-" if members_count == 0 else sequence, "flat": flat}

    end, facts = geometry(0)
    if end != len(data):
        raise ValueError("trailing EWKB bytes")
    return facts


SCALAR_INPUT_SQL = "encode(ST_AsEWKB({expression}, 'NDR'), 'hex')"
SCALAR_OUTPUT_SQL = ("(SELECT row_to_json(t) FROM (SELECT "
                     "encode(ST_AsEWKB(r, 'NDR'), 'hex') AS output_wkb, "
                     "ST_SRID(r) AS output_srid, ST_Zmflag(r) AS output_zm "
                     "FROM (SELECT {result} AS r) u) t)")


def _scalar_expressions(wkt: str, srid: int) -> list[str]:
    """The input and output expressions `outcomes_sql` renders into the stored capture for one scalar case."""
    expression = "NULL::geometry" if wkt == "NULL" else f"ST_SetSRID({quote(wkt)}::geometry, {srid})"
    return [SCALAR_INPUT_SQL.format(expression=expression),
            SCALAR_OUTPUT_SQL.format(result=f"ST_UnaryUnion({expression})")]


def xy_polygons(wkt: str) -> list[list[list[tuple[float, float]]]]:
    """The polygons of an XY POLYGON or MULTIPOLYGON WKT without EMPTY members, each a list of
    rings of points; raises ValueError for any other WKT."""
    match = re.fullmatch(r"(MULTI)?POLYGON\s*\((.*)\)", wkt)
    if match is None or "EMPTY" in wkt or re.search(r"[ZM]\s*\(", wkt):
        raise ValueError(f"not an XY polygonal WKT without EMPTY members: {wkt[:40]}")
    body = match[2] if match[1] else f"({match[2]})"
    return [[[tuple(float(value) for value in point.split()) for point in ring.split(",")]
             for ring in polygon.split("),(")] for polygon in re.findall(r"\(\((.*?)\)\)", body)]


def str_order(x: list[float], y: list[float]) -> list[int]:
    """Item indices in the STR order of `contracts/grouped-region-union.md` ("Scalar cascades",
    Order) for finite keys: by slice, y, x, index, where an item's slice is its position by
    (x, index) divided by ceil(n / s), s the least s >= 1 with s * s >= ceil(n / 10)."""
    if not all(math.isfinite(value) for value in x + y):
        raise ValueError("STR keys must be finite")
    n = len(x)
    by_x = sorted(range(n), key=lambda i: (x[i], i))
    slices = 1
    while slices * slices < -(-n // 10):
        slices += 1
    width = -(-n // slices)
    slice_of = {item: rank // width for rank, item in enumerate(by_x)}
    return sorted(range(n), key=lambda i: (slice_of[i], y[i], x[i], i))


def cascade_sql(wkt: str, srid: int) -> str:
    """The scalar cascade of an XY polygonal input as reference merges: its polygons in STR order
    of their shell boxes' `min + max` sums, leaves [s, e) the union of [s, m) and [m, e),
    m = floor((s + e) / 2), each union the reference's overlay (`ST_Union` with grid size 0, which
    overlays even disjoint operands)."""
    polygons = xy_polygons(wkt)
    x = [min(p[0] for p in polygon[0]) + max(p[0] for p in polygon[0]) for polygon in polygons]
    y = [min(p[1] for p in polygon[0]) + max(p[1] for p in polygon[0]) for polygon in polygons]
    leaves = [f"ST_SetSRID({quote('POLYGON(' + ','.join(ring(r[:-1]) for r in polygons[i]) + ')')}"
              f"::geometry, {srid})" for i in str_order(x, y)]

    def merge(start: int, end: int) -> str:
        if end - start == 1:
            return leaves[start]
        middle = (start + end) // 2
        return f"ST_Union({merge(start, middle)}, {merge(middle, end)}, 0)"

    return merge(0, len(leaves))


def _cascade_expressions(wkt: str, srid: int) -> list[str]:
    """The input and output expressions `outcomes_sql` renders into the stored capture for one divergence case."""
    expression = f"ST_SetSRID({quote(wkt)}::geometry, {srid})"
    return [SCALAR_INPUT_SQL.format(expression=expression),
            SCALAR_OUTPUT_SQL.format(result=cascade_sql(wkt, srid))]


def _output_members(output_wkb: str) -> list[str]:
    return [f"ST_GeomFromEWKB(decode('{output_wkb}', 'hex'))"]


def scalar_capture_sql() -> str:
    """The SQL that captured the scalar fixture, then the supplement and the divergences, but its routing
    queries: each case's outcomes and, where the stored record holds an output geometry, the member
    query of that stored output."""
    texts = []
    for path, cases, expressions in ((SCALAR_FIXTURE, scalar_cases(), _scalar_expressions),
                                     (SCALAR_SUPPLEMENT_FIXTURE, scalar_supplement_cases(), _scalar_expressions),
                                     (SCALAR_DIVERGENCE_FIXTURE, divergence_cases(), _cascade_expressions)):
        stored = {row[0]: row for row in (line.split("\t") for line in
                                          path.read_text(encoding="utf-8").splitlines()[1:])}
        for name, wkt, srid in cases:
            texts.append(outcomes_sql(expressions(wkt, srid)))
            record = dict(zip(SCALAR_FIELDS, stored.get(name, ())))
            if record.get("disposition") == "ok" and record.get("output_wkb", "NULL") != "NULL":
                texts.append(members_sql(_output_members(record["output_wkb"])))
    return "".join(texts)


def scalar_supplement_cases() -> list[tuple[str, str, int]]:
    """The supplement's cases; raises ValueError when there are none or one shares a name or an
    input with another one or with the scalar or region union corpus."""
    cases = list(SCALAR_SUPPLEMENT_CASES)
    names = {name for name, _, _ in scalar_cases()}
    inputs = {digest(f"{wkt}\0{srid}".encode()) for _, wkt, srid in scalar_cases()}
    for line in UNION_FIXTURE.read_text().splitlines()[1:]:
        fields = line.split("\t")
        names.add(fields[0])
        inputs.add(digest(f"{fields[5]}\0{areal_wkb(fields[1])['srid']}".encode()))
    if not cases:
        raise ValueError("supplemental inventory is empty")
    for name, wkt, srid in cases:
        identity = digest(f"{wkt}\0{srid}".encode())
        if name in names or identity in inputs:
            raise ValueError("scalar case name or input identity collision")
        names.add(name)
        inputs.add(identity)
    return cases


def divergence_cases() -> list[tuple[str, str, int]]:
    """The supplement cases `STR_TIE_DIVERGENCES` names, in supplement order; raises ValueError
    when a name is duplicated or names no supplement case."""
    cases = [case for case in scalar_supplement_cases() if case[0] in STR_TIE_DIVERGENCES]
    if len(set(STR_TIE_DIVERGENCES)) != len(STR_TIE_DIVERGENCES) or len(cases) != len(STR_TIE_DIVERGENCES):
        raise ValueError("divergence names are duplicated or name no supplement case")
    return cases


def load_scalar_fixture(path: Path = SCALAR_FIXTURE) -> list[dict[str, str]]:
    return _load_scalar_records(path, scalar_cases())


def load_scalar_supplement(path: Path = SCALAR_SUPPLEMENT_FIXTURE) -> list[dict[str, str]]:
    return _load_scalar_records(path, scalar_supplement_cases())


def load_scalar_divergences(path: Path = SCALAR_DIVERGENCE_FIXTURE) -> list[dict[str, str]]:
    return _load_scalar_records(path, divergence_cases())


def _load_scalar_records(path: Path, cases: list[tuple[str, str, int]]) -> list[dict[str, str]]:
    """The records of the scalar fixture at `path`, one per case of `cases`; raises ValueError
    when one is malformed, differs from its case or its own observations, or is missing."""
    raw = path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("scalar fixture is missing, empty or truncated")
    lines = raw.decode("utf-8").splitlines()
    if not lines or lines[0] != "\t".join(SCALAR_FIELDS):
        raise ValueError("scalar fixture header differs")
    expected = {name: (wkt, srid) for name, wkt, srid in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("scalar case inventory is empty or duplicated")
    records = []
    seen = set()
    for line in lines[1:]:
        values = line.split("\t")
        if len(values) != len(SCALAR_FIELDS) or any(not value for value in values):
            raise ValueError("scalar fixture has an empty, malformed or truncated record")
        row = dict(zip(SCALAR_FIELDS, values, strict=True))
        name = row["name"]
        if name in seen or name not in expected:
            raise ValueError(f"scalar fixture duplicate or extra case: {name}")
        seen.add(name)
        wkt, srid = expected[name]
        if row["input_wkt"] != wkt or row["input_srid"] != str(srid):
            raise ValueError(f"{name}: input differs from case inventory")
        if row["input_sha256"] != digest(f"{wkt}\0{srid}".encode()) or row["record_sha256"] != digest("\t".join(values[:-1]).encode()):
            raise ValueError(f"{name}: record identity differs")
        decoded = {}
        for field in ("input_wkb", "output_wkb"):
            value = row[field]
            if value != "NULL" and (not re.fullmatch(r"[0-9a-f]+", value) or len(value) < 18 or len(value) % 2):
                raise ValueError(f"{name}: malformed {field}")
            if value != "NULL":
                decoded[field] = areal_wkb(value)
        if wkt == "NULL":
            if row["input_wkb"] != "NULL":
                raise ValueError(f"{name}: NULL input differs from WKB")
        else:
            marker = re.fullmatch(r"(POLYGON|MULTIPOLYGON)(?: (ZM|Z|M))?\s*.*", wkt)
            if marker is None or "input_wkb" not in decoded:
                raise ValueError(f"{name}: input WKT or WKB missing")
            family = {"POLYGON": 3, "MULTIPOLYGON": 6}[marker[1]]
            axes = {None: 0, "Z": 2, "M": 1, "ZM": 3}[marker[2]]
            facts = decoded["input_wkb"]
            if (facts["family"], facts["zm"], facts["srid"]) != (family, axes, srid):
                raise ValueError(f"{name}: input EWKB type, axes or SRID differs from inventory")
        if row["disposition"] == "ok":
            if row["sqlstate"] != "00000" or row["error_message_hex"] != "NULL" or row["output_null"] not in ("t", "f"):
                raise ValueError(f"{name}: malformed successful outcome")
            if (row["output_null"] == "t") != (row["output_wkb"] == "NULL"):
                raise ValueError(f"{name}: NULL state differs from WKB")
            if row["output_null"] == "t" and any(row[field] != "NULL" for field in
                    ("output_type", "output_empty", "output_srid", "output_zm", "output_members", "output_member_sequences")):
                raise ValueError(f"{name}: malformed NULL observation")
            if row["output_null"] == "f" and (row["output_empty"] not in ("t", "f") or
               row["output_type"] not in ("ST_Polygon", "ST_MultiPolygon", "ST_GeometryCollection") or
               not row["output_srid"].isdigit() or row["output_zm"] not in ("0", "1", "2", "3") or
               not row["output_members"].isdigit()):
                raise ValueError(f"{name}: malformed geometry observation")
            if row["output_null"] == "f":
                facts = decoded["output_wkb"]
                observed = (row["output_type"], row["output_empty"], row["output_srid"],
                            row["output_zm"], row["output_members"], row["output_member_sequences"])
                intrinsic = ({3: "ST_Polygon", 6: "ST_MultiPolygon", 7: "ST_GeometryCollection"}[facts["family"]],
                             "t" if facts["empty"] else "f", str(facts["srid"]), str(facts["zm"]),
                             str(facts["members"]), facts["sequence"])
                if observed != intrinsic:
                    raise ValueError(f"{name}: output observation differs from EWKB")
        elif row["disposition"] == "error":
            if not re.fullmatch(r"[0-9A-Z]{5}", row["sqlstate"]) or row["sqlstate"] == "00000" or \
                    not re.fullmatch(r"(?:[0-9a-f]{2})+", row["error_message_hex"]) or any(row[field] != "NULL" for field in
                    ("output_wkb", "output_type", "output_empty", "output_srid", "output_zm", "output_members", "output_member_sequences")):
                raise ValueError(f"{name}: malformed reference error")
            if row["output_null"] != "t":
                raise ValueError(f"{name}: malformed error NULL state")
            try:
                bytes.fromhex(row["error_message_hex"]).decode("utf-8")
            except UnicodeError:
                raise ValueError(f"{name}: malformed reference error") from None
        else:
            raise ValueError(f"{name}: unknown disposition")
        records.append(row)
    if seen != expected.keys() or not records:
        raise ValueError(f"scalar fixture missing cases: {sorted(expected.keys() - seen)}")
    return records


def check_union_inventory() -> None:
    lines = UNION_FIXTURE.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "name\tinput_wkb\tunion_wkb\tunion_area\tbuffer0_wkb\tinput_wkt":
        raise ValueError("region union fixture header differs")
    actual = [line.split("\t") for line in lines[1:]]
    expected = union_cases()
    if not expected or len(actual) != len(expected) or any(len(row) != 6 or
            (row[0], row[5]) != case or any(not value for value in row)
            for row, case in zip(actual, expected, strict=True)):
        raise ValueError("region union fixture differs from case inventory")


def overlay_cases() -> list[tuple[str, str, str]]:
    cases = [
        ("squares", "POLYGON((0 0,2 0,2 2,0 2,0 0))", "POLYGON((1 1,3 1,3 3,1 3,1 1))"),
        ("contained", "POLYGON((0 0,10 0,10 10,0 10,0 0))", "POLYGON((2 2,4 2,4 4,2 4,2 2))"),
        ("shared-edge", "POLYGON((0 0,2 0,2 2,0 2,0 0))", "POLYGON((2 0,4 0,4 2,2 2,2 0))"),
        ("identical", "POLYGON((0 0,1 0,1 1,0 1,0 0))", "POLYGON((0 0,1 0,1 1,0 1,0 0))"),
        ("disjoint", "POLYGON((0 0,1 0,1 1,0 1,0 0))", "POLYGON((5 5,6 5,6 6,5 6,5 5))"),
        ("holed", "POLYGON((0 0,10 0,10 10,0 10,0 0),(3 3,3 7,7 7,7 3,3 3))",
         "POLYGON((2 4,8 4,8 6,2 6,2 4))"),
        ("triangle-cut", "POLYGON((0 0,6 0,3 5,0 0))", "POLYGON((1 -1,5 -1,5 2,1 2,1 -1))"),
    ]
    rng = random.Random(97)
    for k in range(10):
        a = star(rng, 0, 0, rng.uniform(3, 8), rng.randint(3, 20), rng.choice([0.0, 0.5]))
        b = star(rng, rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(3, 8),
                 rng.randint(3, 20), rng.choice([0.0, 0.5]))
        cases.append((f"random-{k}", polygon(a), polygon(b)))
    return cases


# Reference areas use origin-shifted inputs to avoid ill-conditioned offset
# rounding (at 1e9, snap-rounded areas can differ by 1e-3 or become EMPTY).
# "refused"/"floating" classify engine outcomes, not the reference's noder:
# a refused row's floating noding leaves noded edges that cross. The 1e9
# rows' SQL answers (walk-1e9-empty EMPTY; grid-1e9 and walk-1e9 3.3e-4 and
# 1.2e-3 from the origin-shifted area) are reference divergences.
# Tuple: name, expectation, offset, distance, points relative to offset.

def snap_cases() -> list[tuple[str, str, float, float, list[tuple[float, float]]]]:
    return [
        ('walk-1e9-empty', 'refused', 1000000000.0, 0.001,
         [(0.0, 0.0), (-2.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (2.0, 0.0), (0.0, -2.0), (2.0, -2.0), (4.0, -3.0), (2.0, -4.0), (1.0, -5.0), (3.0, -5.0), (3.0, -3.0), (3.0, -4.0), (4.0, -2.0), (3.0, -4.0), (2.0, -3.0), (0.0, -3.0), (0.0, -5.0), (2.0, -6.0), (2.0, -4.0), (0.0, -5.0), (-2.0, -5.0), (-1.0, -3.0), (0.0, -4.0), (1.0, -6.0), (2.0, -8.0), (2.0, -10.0), (4.0, -11.0), (6.0, -11.0), (7.0, -13.0), (6.0, -14.0), (7.0, -16.0), (6.0, -17.0), (5.0, -15.0), (5.0, -17.0), (5.0, -15.0), (4.0, -13.0), (3.0, -14.0), (1.0, -15.0), (-1.0, -16.0), (-1.0, -18.0), (-3.0, -18.0)]),
        ('grid-1e9', 'refused', 1000000000.0, 0.5,
         [(1.0, 1.0), (0.0, 1.0), (4.0, 4.0), (0.0, 1.0), (4.0, 0.0), (0.0, 1.0), (4.0, 2.0), (1.0, 2.0), (2.0, 1.0), (0.0, 2.0), (3.0, 2.0), (4.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 2.0), (2.0, 3.0), (2.0, 3.0), (3.0, 2.0), (0.0, 4.0), (0.0, 0.0), (3.0, 0.0), (1.0, 0.0), (0.0, 1.0), (3.0, 0.0), (1.0, 2.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 4.0), (1.0, 3.0)]),
        ('walk-1e9', 'refused', 1000000000.0, 0.1,
         [(0.0, 0.0), (1.3, 0.0), (1.9, 1.3), (1.9, 2.6), (3.2, 2.9), (3.8, 4.1), (3.7, 2.7), (2.9, 3.8), (2.6, 2.5), (1.6, 1.5), (1.1, 0.3), (-0.2, 0.7), (-0.2, 2.0), (0.9, 1.3), (0.8, -0.1), (1.9, 0.6), (0.8, 1.4), (-0.4, 1.9), (-0.7, 3.3), (0.5, 2.6), (1.8, 2.4), (0.8, 3.3), (-0.3, 4.1), (-0.4, 5.5), (0.5, 4.5), (-0.5, 3.6), (-0.1, 2.3), (0.2, 3.6), (1.1, 2.6), (0.3, 1.5), (1.7, 1.4), (0.5, 0.7), (0.4, -0.6), (1.2, 0.5), (0.0, -0.2), (-0.9, 0.9), (-1.2, 2.2), (-1.2, 3.5), (-0.1, 2.7), (-1.2, 1.9), (0.1, 2.2), (1.0, 3.2), (1.0, 4.5), (-0.1, 3.8), (-0.6, 2.5), (-1.1, 1.3), (0.1, 0.7), (-1.1, 0.2), (-0.3, -0.9), (0.9, -1.5), (-0.4, -1.0), (-0.3, -2.4), (0.3, -1.2), (-0.7, -0.3), (-0.7, 1.1), (-1.9, 1.7), (-1.2, 0.6), (-2.1, 1.6), (-0.7, 1.8), (-0.6, 0.5), (-1.1, 1.7), (0.0, 0.9), (-1.3, 1.3), (0.0, 0.8), (1.3, 0.8), (0.0, 0.9), (1.3, 1.3), (1.8, 0.0), (0.6, -0.6), (-0.7, -0.1), (-0.7, -1.5), (-0.9, -0.1), (-0.7, 1.2)]),
        ('grid-1e6', 'floating', 1000000.0, 0.001,
         [(0.0, 4.0), (4.0, 4.0), (3.0, 3.0), (4.0, 1.0), (2.0, 4.0), (0.0, 0.0), (0.0, 2.0), (1.0, 3.0), (0.0, 4.0), (3.0, 3.0), (3.0, 1.0), (4.0, 4.0), (1.0, 0.0), (2.0, 2.0), (1.0, 4.0), (4.0, 3.0), (3.0, 0.0), (2.0, 1.0), (3.0, 3.0), (3.0, 4.0), (2.0, 2.0), (4.0, 4.0), (2.0, 3.0), (4.0, 2.0), (4.0, 3.0), (3.0, 3.0), (1.0, 3.0), (2.0, 3.0), (0.0, 0.0), (2.0, 1.0), (0.0, 2.0), (2.0, 0.0), (0.0, 2.0)]),
        ('grid-origin', 'floating', 0.0, 0.001,
         [(3.0, 2.0), (3.0, 2.0), (0.0, 3.0), (0.0, 3.0), (2.0, 3.0), (3.0, 2.0), (4.0, 0.0), (1.0, 3.0), (4.0, 3.0), (4.0, 3.0), (4.0, 1.0), (2.0, 1.0), (2.0, 1.0), (4.0, 1.0), (1.0, 1.0), (3.0, 1.0), (0.0, 0.0), (3.0, 0.0)]),
        ('walk-1e6', 'refused', 1000000.0, 0.1,
         [(0.0, 0.0), (-2.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (2.0, 0.0), (0.0, -2.0), (2.0, -2.0), (4.0, -3.0), (2.0, -4.0), (1.0, -5.0), (3.0, -5.0), (3.0, -3.0), (3.0, -4.0), (4.0, -2.0), (3.0, -4.0), (2.0, -3.0), (0.0, -3.0), (0.0, -5.0), (2.0, -6.0), (2.0, -4.0), (0.0, -5.0), (-2.0, -5.0), (-1.0, -3.0), (0.0, -4.0), (1.0, -6.0), (2.0, -8.0), (2.0, -10.0), (4.0, -11.0), (6.0, -11.0), (7.0, -13.0), (6.0, -14.0), (7.0, -16.0), (6.0, -17.0), (5.0, -15.0), (5.0, -17.0), (5.0, -15.0), (4.0, -13.0), (3.0, -14.0), (1.0, -15.0), (-1.0, -16.0), (-1.0, -18.0), (-3.0, -18.0)]),
        ('grid-1e6-wide', 'floating', 1000000.0, 0.25,
         [(1.0, 4.0), (0.0, 4.0), (0.0, 2.0), (0.0, 2.0), (0.0, 1.0), (4.0, 0.0), (3.0, 1.0), (3.0, 3.0), (3.0, 1.0), (2.0, 3.0), (1.0, 4.0), (3.0, 1.0), (0.0, 3.0), (4.0, 4.0), (3.0, 0.0), (2.0, 2.0), (1.0, 3.0), (4.0, 0.0), (1.0, 4.0), (3.0, 4.0), (0.0, 0.0), (4.0, 1.0), (2.0, 1.0), (1.0, 2.0), (1.0, 4.0), (1.0, 2.0), (2.0, 4.0), (2.0, 3.0), (1.0, 4.0), (2.0, 3.0), (3.0, 0.0), (1.0, 4.0), (3.0, 1.0), (2.0, 0.0), (0.0, 0.0), (4.0, 0.0)]),
    ]


# (column, its rows' WKT): an EMPTY member is a ringless part, POLYGON EMPTY
# a Polygon row with no part. The first column (32 rings) ends in a ringless
# part, an EMPTY member or Polygon precedes a LineString row in the next two,
# the fourth holds rows with no ring at all, and the last every Multi case of
# the EMPTY-member oracle.
def ringless_columns() -> list[tuple[str, list[str]]]:
    square = polygon(box(0, 0, 4, 4))
    holed = "(" + ring(box(10, 0, 13, 3)) + "," + ring(list(reversed(box(11, 1, 12, 2)))) + ")"
    multi = f"MULTIPOLYGON(EMPTY,{square[len('POLYGON'):]},EMPTY,{holed},EMPTY)"
    line_row = "LINESTRING(20 0,22 0,22 2,20 2)"
    return [
        ("multipolygon-after-polygons", [square] * 29 + [multi]),
        ("multipolygon-then-line",
         [f"MULTIPOLYGON({square[len('POLYGON'):]},EMPTY)", line_row]),
        ("polygon-then-line", ["POLYGON EMPTY", line_row]),
        ("no-ring", ["POLYGON EMPTY", "MULTIPOLYGON(EMPTY,EMPTY)"]),
        ("empty-members", [wkt for name, wkt in EMPTY_MEMBER_CASES
                           if name.startswith("multi")]),
    ]


RINGLESS_DISTANCES = (0.75, 0.0, -0.25)


def quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


BUFFER_SQL = """
WITH c(i, g, d, p, probe) AS (VALUES {values}),
b AS (SELECT i, g, d, p, probe,
             ST_Buffer(CASE WHEN probe IS NULL THEN g ELSE ST_Reverse(g) END, d, p) AS r FROM c)
SELECT i, encode(ST_AsBinary(g, 'NDR'), 'hex'), encode(ST_AsBinary(r, 'NDR'), 'hex'),
       encode(float8send(ST_Area(r)), 'hex'), ST_NPoints(r),
       coalesce(ST_Covers(r, probe)::text, '-'), coalesce(ST_Covers(ST_Buffer(g, d, p), probe)::text, '-')
FROM b ORDER BY i;
"""


def buffer_sql(max_quad: bool) -> str:
    def probe(name: str) -> str:
        at = REFERENCE_DEFECTS.get(name)
        return "NULL::geometry" if at is None else f"{quote(f'POINT({at[0]!r} {at[1]!r})')}::geometry"

    return BUFFER_SQL.format(values=",\n".join(
        f"({i}, {quote(wkt)}::geometry, {d!r}::float8, "
        f"{quote(f'quad_segs={quad}' if quad else '')}, {probe(name)})"
        for i, (name, _, wkt, d, quad) in enumerate(buffer_cases(max_quad))))


UNION_SQL = """
WITH c(i, g) AS (VALUES {values})
SELECT i, encode(ST_AsBinary(g, 'NDR'), 'hex'), encode(ST_AsBinary(ST_UnaryUnion(g), 'NDR'), 'hex'),
       encode(float8send(ST_Area(ST_UnaryUnion(g))), 'hex'),
       encode(ST_AsBinary(ST_Buffer(g, 0), 'NDR'), 'hex')
FROM c ORDER BY i;
"""


def union_sql() -> str:
    return UNION_SQL.format(values=",\n".join(f"({i}, {quote(wkt)}::geometry)"
                                              for i, (_, wkt) in enumerate(union_cases())))


OVERLAY_SQL = """
WITH c(i, a, b) AS (VALUES {values})
SELECT i, encode(ST_AsBinary(a, 'NDR'), 'hex'), encode(ST_AsBinary(b, 'NDR'), 'hex'),
       encode(ST_AsBinary(ST_Intersection(a, b), 'NDR'), 'hex'),
       encode(ST_AsBinary(ST_Difference(a, b), 'NDR'), 'hex')
FROM c ORDER BY i;
"""


def overlay_sql() -> str:
    return OVERLAY_SQL.format(values=",\n".join(f"({i}, {quote(a)}::geometry, {quote(b)}::geometry)"
                                                for i, (_, a, b) in enumerate(overlay_cases())))


SNAP_SQL = """
WITH c(i, g, o, d) AS (VALUES {values})
SELECT i, encode(ST_AsBinary(g, 'NDR'), 'hex'),
       encode(float8send(ST_Area(ST_Translate(ST_Buffer(g, d), -o, -o))), 'hex'),
       encode(float8send(ST_Area(ST_Buffer(ST_Translate(g, -o, -o), d))), 'hex')
FROM c ORDER BY i;
"""


SNAP_MODEL_COLUMNS = ["model_area", "model_boundary"]


def snap_model_rows() -> dict[str, list[str]]:
    """Each snap case's model columns: the area and pieces' boundary length of its buffer
    (buffer_area_model.line_buffer, quad_segs 8) with the input moved back to the origin,
    each as binary64 round-trip text. The stored input is offset + x rounded, and moving it
    back subtracts the offset exactly."""
    out = {}
    for name, _, offset, d, points in snap_cases():
        moved = [((offset + x) - offset, (offset + y) - offset) for x, y in points]
        area, boundary = buffer_area_model.line_buffer(moved, d)
        out[name] = [repr(float(area)), repr(boundary)]
    return out


def _snap_table() -> tuple[list[str], list[list[str]]]:
    lines = SNAP_FIXTURE.read_text().splitlines()
    return lines[0].split("\t"), [line.split("\t") for line in lines[1:]]


# The model's area against the SQL oracle's for the input moved to the origin: GEOS also
# simplifies the line within 1/100 of the distance and works in binary64 (5.6e-9 at most).
SNAP_MODEL_AGREEMENT = 1e-8


def check_snap_model() -> int:
    """1 after naming the first stored model value that differs from the model or whose area
    differs from the stored reference_area by more than SNAP_MODEL_AGREEMENT relative, or a
    table without the model columns or with other rows than the cases; else 0."""
    header, rows = _snap_table()
    model = snap_model_rows()
    if header[-2:] != SNAP_MODEL_COLUMNS or [row[0] for row in rows] != list(model):
        print(f"{SNAP_FIXTURE.name}: not the snap cases with {SNAP_MODEL_COLUMNS}", file=sys.stderr)
        return 1
    reference = header.index("reference_area")
    for row in rows:
        area = float(model[row[0]][0])
        if row[-2:] != model[row[0]] or not abs(area - float(row[reference])) <= SNAP_MODEL_AGREEMENT * area:
            print(f"{SNAP_FIXTURE.name} {row[0]}: stored {row[-2:]}, model {model[row[0]]}, "
                  f"reference_area {row[reference]}", file=sys.stderr)
            return 1
    return 0


def write_snap_model() -> None:
    """Writes the model columns into buffer-snap-oracle.tsv, keeping its captured columns,
    and reseals the manifest with this generator's fields."""
    header, rows = _snap_table()
    if header[-2:] == SNAP_MODEL_COLUMNS:
        header, rows = header[:-2], [row[:-2] for row in rows]
    model = snap_model_rows()
    text = "\t".join(header + SNAP_MODEL_COLUMNS) + "\n"
    text += "".join("\t".join(row + model[row[0]]) + "\n" for row in rows)
    SNAP_FIXTURE.write_text(text)
    manifest = json.loads(MANIFEST.read_text())
    names = set(manifest.pop("sha256"))
    manifest.pop("capture_sha256")
    manifest.update(rendered_fields(GENERATOR, fixture_cases()))
    MANIFEST.write_bytes(oracle_manifest.seal(FIXTURES, manifest, names, capture=capture_sql()))


def snap_sql() -> str:
    def wkt(offset: float, points: list[tuple[float, float]]) -> str:
        return "LINESTRING(" + ",".join(f"{offset + x!r} {offset + y!r}" for x, y in points) + ")"

    return SNAP_SQL.format(values=",\n".join(
        f"({i}, {quote(wkt(offset, points))}::geometry, {offset!r}::float8, {d!r}::float8)"
        for i, (_, _, offset, d, points) in enumerate(snap_cases())))


RINGLESS_SQL = """
WITH c(i, g, d) AS (VALUES {values}),
b AS (SELECT i, g, ST_Buffer(g, d, 'quad_segs=8') AS r FROM c)
SELECT i, ST_GeometryType(r), ST_IsEmpty(r), ST_NPoints(r),
       encode(float8send(ST_Area(r)), 'hex')
FROM b ORDER BY i;
"""


def _ringless_cases() -> list[tuple[str, int, str, float]]:
    return [(column, row, wkt, d) for column, rows in ringless_columns()
            for row, wkt in enumerate(rows) for d in RINGLESS_DISTANCES]


def ringless_sql() -> str:
    return RINGLESS_SQL.format(values=",\n".join(f"({i}, {quote(wkt)}::geometry, {d!r}::float8)"
                                                 for i, (_, _, wkt, d) in enumerate(_ringless_cases())))


def capture_sql() -> str:
    """The recorded capture SQL that `buffer-oracle-manifest.json` pins, in fixture order."""
    return "".join(render() for render in (lambda: buffer_sql(False), lambda: buffer_sql(True), union_sql,
                                           overlay_sql, snap_sql, ringless_sql,
                                           lambda: outcomes_sql(nonfinite_expressions())))


def fixture_cases() -> dict:
    """The cases of each fixture `buffer-oracle-manifest.json` records."""
    return {
        BUFFER_FIXTURE: [buffer_cases(False), sorted(REFERENCE_DEFECTS.items())],
        MAX_QUAD_FIXTURE: buffer_cases(True),
        UNION_FIXTURE: union_cases(),
        OVERLAY_FIXTURE: overlay_cases(),
        SNAP_FIXTURE: snap_cases(),
        RINGLESS_FIXTURE: [ringless_columns(), RINGLESS_DISTANCES],
        NONFINITE_FIXTURE: [(name, nonfinite_wkb(points, poly), d)
                            for name, points, poly, d in nonfinite_cases()]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("mode", choices=["check", "scalar-check", "snap-model"])
    args = parser.parse_args()
    if args.mode == "snap-model":
        write_snap_model()
        return 0
    if args.mode == "scalar-check":
        load_scalar_fixture()
        load_scalar_supplement()
        load_scalar_divergences()
        check_union_inventory()
        return check(SCALAR_MANIFEST, GENERATOR, {
            SCALAR_FIXTURE: scalar_cases(),
            SCALAR_SUPPLEMENT_FIXTURE: scalar_supplement_cases(),
            SCALAR_DIVERGENCE_FIXTURE: divergence_cases()},
            scalar_capture_sql, GEOMETRY_FIXTURE_FILES)
    if check_snap_model():
        return 1
    return check(MANIFEST, GENERATOR, fixture_cases(), capture_sql, GEOMETRY_FIXTURE_FILES)


if __name__ == "__main__":
    sys.exit(main())
