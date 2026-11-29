#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check captured SQL oracle answers for the cugeo-geometry-cuda region overlay.

Owns geometry-overlay-oracle.tsv, geometry-overlay-nonfinite-oracle.tsv and
geometry-overlay-manifest.json under backends/cuda/tests/geometry/fixtures.
Each case/operation retains operands, polygonal and whole results, type,
area bits, point count, emptiness, contacts or SQLSTATE. NULL is empty hex;
little-endian EWKB omits SRID but preserves EMPTY MultiPolygon members.
A row whose reference answer is a reference defect holds an exact rational
model's answer, shells clockwise, and names the defect in `reference_defect`;
other rows remain independent pinned SQL captures. check is offline.

    uv run python tools/geometry_overlay_oracle.py check
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "backends/cuda/tests/geometry/fixtures/geometry-overlay-oracle.tsv"
NONFINITE = FIXTURE.with_name("geometry-overlay-nonfinite-oracle.tsv")
MANIFEST = FIXTURE.with_name("geometry-overlay-manifest.json")
GENERATOR = "tools/geometry_overlay_oracle.py"
sys.path.insert(0, str(ROOT / "tools"))
from oracle_support import GEOMETRY_FIXTURE_FILES, check  # noqa: E402
import wkb_emptiness_file_fixture as wkb  # noqa: E402
OPERATIONS = {
    "intersection": "ST_Intersection",
    "difference": "ST_Difference",
    "union": "ST_Union",
    "symdifference": "ST_SymDifference",
}


def ring(points: list[tuple[float, float]]) -> str:
    closed = points + [points[0]]
    return "(" + ",".join(f"{x!r} {y!r}" for x, y in closed) + ")"


def box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def polygon(*rings: list[tuple[float, float]]) -> str:
    return "POLYGON(" + ",".join(ring(r) for r in rings) + ")"


def multipolygon(*polygons: list[list[tuple[float, float]]]) -> str:
    return "MULTIPOLYGON(" + ",".join("(" + ",".join(ring(r) for r in p) + ")"
                                      for p in polygons) + ")"


def star(rng: random.Random, cx: float, cy: float, radius: float, n: int,
         spread: float) -> list[tuple[float, float]]:
    points = []
    for i in range(n):
        angle = 2.0 * math.pi * i / n
        r = radius * (1.0 - spread * rng.random())
        points.append((round(cx + r * math.cos(angle), 6), round(cy + r * math.sin(angle), 6)))
    return points


def shifted(points: list[tuple[float, float]], dx: float, dy: float) -> list[tuple[float, float]]:
    return [(x + dx, y + dy) for x, y in points]


def dense(points: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    """Densify ring edges to exercise oracle clipping."""
    out = []
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        out.extend((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n))
    return out


# A square whose ring doubles back along a segment outside it.
COLLAPSED_H = "POLYGON((0 0,1 0,2 0,1 0,0 0))"
COLLAPSED_V = "POLYGON((0 0,0 1,0 2,0 1,0 0))"
SPIKE_OUT = "POLYGON((0 0,4 0,4 4,0 4,0 2,-2 2,0 2,0 0))"
# Two fragments of one parcel whose boundaries interleave within 3.5e-14.
NEAR_COLLINEAR_A = polygon([(709.2132294144121, 402.96233558724913),
                            (709.350569182055, 402.8493140095203),
                            (709.4894299602688, 402.70007702918315),
                            (709.0, 402.62622897855084), (709.0, 403.0), (709.1466039969388, 403.0)])
NEAR_COLLINEAR_B = polygon([(709.2811136046588, 402.9239595701423),
                            (709.3901352261677, 402.8067914410656),
                            (709.367943955262, 402.6817465112804),
                            (709.0, 402.62622897855084), (709.0, 403.0), (709.1466039969388, 403.0)])


def cases() -> list[tuple[str, str | None, str | None]]:
    square = box(0, 0, 2, 2)
    out = [
        ("squares", polygon(square), polygon(box(1, 1, 3, 3))),
        ("contained", polygon(box(0, 0, 10, 10)), polygon(box(2, 2, 4, 4))),
        ("container", polygon(box(2, 2, 4, 4)), polygon(box(0, 0, 10, 10))),
        ("shared-edge", polygon(square), polygon(box(2, 0, 4, 2))),
        ("partial-edge", polygon(square), polygon(box(2, 1, 4, 3))),
        ("corner", polygon(square), polygon(box(2, 2, 4, 4))),
        ("mixed", polygon(box(0, 0, 3, 3)),
         multipolygon([box(1, 1, 2, 2)], [box(3, 0, 4, 1)])),
        ("area-and-point", polygon(box(0, 0, 3, 3)),
         multipolygon([box(1, 1, 2, 2)], [box(3, 3, 4, 4)])),
        ("inner-touch", polygon(box(0, 0, 4, 4)), polygon([(0, 1), (1, 1), (1, 2), (0, 2)])),
        ("identical", polygon(square), polygon(square)),
        ("identical-ccw-cw", polygon(square), polygon(list(reversed(square)))),
        ("disjoint", polygon(square), polygon(box(5, 5, 6, 6))),
        ("disjoint-multi", multipolygon([box(0, 0, 1, 1)], [box(2, 0, 3, 1)]),
         polygon(box(5, 5, 6, 6))),
        ("boxes-meet", polygon([(0, 0), (4, 0), (0, 4)]), polygon([(4, 4), (4, 1), (1, 4)])),
        ("boxes-touch", polygon(square), polygon(box(2, 3, 4, 5))),
        ("holed", polygon(box(0, 0, 10, 10), box(3, 3, 7, 7)), polygon(box(2, 4, 8, 6))),
        ("in-hole", polygon(box(0, 0, 10, 10), box(3, 3, 7, 7)), polygon(box(4, 4, 6, 6))),
        ("hole-edge", polygon(box(0, 0, 10, 10), box(3, 3, 7, 7)), polygon(box(3, 3, 5, 5))),
        ("both-holed", polygon(box(0, 0, 10, 10), box(2, 2, 4, 4)),
         polygon(box(3, 3, 12, 12), box(6, 6, 8, 8))),
        ("shell-touches-hole", polygon(box(0, 0, 10, 10), [(0, 5), (5, 3), (5, 7)]),
         polygon(box(-1, 4, 6, 6))),
        ("multi-both", multipolygon([box(0, 0, 2, 2)], [box(4, 0, 6, 2)]),
         multipolygon([box(1, 1, 5, 3)], [box(1, -3, 5, -1)])),
        ("multi-merge", multipolygon([box(0, 0, 2, 2)], [box(3, 0, 5, 2)]),
         polygon(box(1, 0.5, 4, 1.5))),
        ("triangle-cut", polygon([(0, 0), (6, 0), (3, 5)]), polygon(box(1, -1, 5, 2))),
        ("repeated-points", "POLYGON((0 0,1 0,1 0,1 1,0 1,0 0))",
         "POLYGON((0.5 0.5,2 0.5,2 0.5,2 2,0.5 2,0.5 0.5))"),
        ("collinear-overlap", polygon([(0, 0), (4, 0), (4, 1), (0, 1)]),
         polygon([(1, 1), (3, 1), (3, 2), (1, 2)])),
        ("collinear-vertices", polygon([(0, 0), (1, 0), (2, 0), (2, 2), (0, 2)]),
         polygon(box(1, -1, 3, 1))),
        ("thin-sliver", polygon(box(0, 0, 1, 1)), polygon([(0.5, -1), (0.5000001, -1), (0.5, 2)])),
        ("offset-1e6", polygon(shifted(box(0, 0, 2, 2), 1e6, 1e6)),
         polygon(shifted(box(1, 1, 3, 3), 1e6, 1e6))),
        ("geographic", polygon([(-73.99, 40.75), (-73.98, 40.75), (-73.98, 40.76),
                                (-73.99, 40.76)]),
         polygon([(-73.985, 40.745), (-73.97, 40.755), (-73.985, 40.765)])),
        ("tiny", polygon(box(0, 0, 1e-9, 1e-9)), polygon(box(5e-10, 5e-10, 2e-9, 2e-9))),
        ("empty-a", "POLYGON EMPTY", polygon(square)),
        ("empty-multi-a", "MULTIPOLYGON EMPTY", polygon(square)),
        ("empty-b", polygon(square), "MULTIPOLYGON EMPTY"),
        ("empty-both", "MULTIPOLYGON EMPTY", "POLYGON EMPTY"),
        ("null-a", None, polygon(square)),
        ("null-b", polygon(square), None),
        ("invalid-a", multipolygon([box(0, 0, 2, 2)], [box(1, 1, 3, 3)]), polygon(box(0, 0, 4, 4))),
        ("invalid-bowtie", polygon([(0, 0), (2, 2), (2, 0), (0, 2)]), polygon(box(0, 0, 4, 4))),
        ("line-operand", "LINESTRING(-1 0.5,2 0.5)", polygon(box(0, 0, 1, 1))),
        # Operands much larger than the result: the geometry oracle clips their rings.
        ("clip-u-shape", polygon(dense([(0, -40), (10, -40), (10, 5), (7, 5), (7, -30),
                                        (3, -30), (3, 5), (0, 5)], 1.0)),
         polygon(box(-1, 2, 11, 4))),
        ("clip-far-part", multipolygon([box(0, 0, 2, 2)], [box(50, 50, 52, 52)],
                                       [dense(box(-30, 1, -20, 30), 2.0)]),
         polygon(box(1, 1, 3, 3))),
        ("clip-holes", polygon(dense(box(-50, -50, 50, 50), 5.0), box(1, 1, 2, 2),
                               box(30, 30, 40, 40)),
         polygon(box(0, 0, 3, 3))),
        ("clip-boundary", polygon(dense(box(-50, -50, 2, 50), 0.7)), polygon(box(0, 0, 4, 4))),
        ("clip-small-a", polygon(box(0, 0, 1, 1)),
         polygon(dense([(-30, -30), (0.5, -30), (0.5, 0.5), (30, 0.5), (30, 30), (-30, 30)],
                       0.9))),
        # Review additions.
        ("island-in-hole", multipolygon([box(0, 0, 10, 10), box(2, 2, 8, 8)], [box(4, 4, 6, 6)]),
         polygon(box(3, 3, 7, 7))),
        ("island-vs-ring", multipolygon([box(0, 0, 10, 10), box(2, 2, 8, 8)], [box(4, 4, 6, 6)]),
         polygon(box(1, 1, 9, 9), box(3, 3, 7, 7))),
        ("identical-rotated", polygon(square), "POLYGON((2 0,2 2,0 2,0 0,2 0))"),
        ("identical-multi", multipolygon([box(0, 0, 1, 1)], [box(2, 2, 3, 3)]),
         multipolygon([box(2, 2, 3, 3)], [box(0, 0, 1, 1)])),
        ("parts-touch-vertex", multipolygon([box(0, 0, 1, 1)], [box(1, 1, 2, 2)]),
         polygon(box(0.5, 0.5, 1.5, 1.5))),
        ("union-makes-hole", polygon([(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (3, 2), (3, 3),
                                      (0, 3)]),
         polygon(box(2, 0, 4, 3))),
        ("split-bar", multipolygon([box(0, 0, 1, 3)], [box(2, 0, 3, 3)], [box(4, 0, 5, 3)]),
         polygon(box(-1, 1, 6, 2))),
        ("bar-minus-teeth", polygon(box(-1, 1, 6, 2)),
         multipolygon([box(0, 0, 1, 3)], [box(2, 0, 3, 3)], [box(4, 0, 5, 3)])),
        ("near-coincident", polygon(box(0, 0, 1, 1)),
         polygon([(0.9999999999999999, 0), (2, 0), (2, 1), (1.0000000000000002, 1)])),
        ("sliver-1ulp", polygon(box(0, 0, 1, 1)), polygon(box(0.9999999999999999, 0, 2, 1))),
        ("offset-1e12", polygon(shifted(box(0, 0, 2.5, 2.5), 1e12, -1e12)),
         polygon(shifted([(1, 1), (3.3, 1.2), (2.7, 3.1)], 1e12, -1e12))),
        ("offset-1e15", polygon(shifted(box(0, 0, 3, 3), 1e15, 1e15)),
         polygon(shifted([(1, 1), (5, 2), (2, 5)], 1e15, 1e15))),
        ("huge-1e150", polygon([(0, 0), (3e150, 0), (3e150, 3e150), (0, 3e150)]),
         polygon([(1e150, 1e150), (5e150, 2e150), (2e150, 5e150)])),
        ("negative-zero", "POLYGON((-0 -0,2 -0,2 2,-0 2,-0 -0))", polygon(box(1, -1, 3, 1))),
        ("hole-shares-b-edge", polygon(box(0, 0, 10, 10), box(3, 3, 7, 7)),
         polygon(box(7, 3, 9, 7))),
        ("b-fills-hole", polygon(box(0, 0, 10, 10), box(3, 3, 7, 7)), polygon(box(3, 3, 7, 7))),
        ("ccw-shell-cw-hole", "POLYGON((0 0,10 0,10 10,0 10,0 0),(3 3,3 7,7 7,7 3,3 3))",
         polygon(box(2, 4, 8, 6))),
        ("cw-shell-ccw-hole", "POLYGON((0 0,0 10,10 10,10 0,0 0),(3 3,7 3,7 7,3 7,3 3))",
         polygon(box(2, 4, 8, 6))),
        ("star-vs-rotated", polygon([(0, 3), (1, 1), (3, 0), (1, -1), (0, -3), (-1, -1), (-3, 0),
                                     (-1, 1)]),
         polygon([(2.1213203435596424, 2.1213203435596424), (1.4142135623730951, 0),
                  (2.1213203435596424, -2.1213203435596424), (0, -1.4142135623730951),
                  (-2.1213203435596424, -2.1213203435596424), (-1.4142135623730951, 0),
                  (-2.1213203435596424, 2.1213203435596424), (0, 1.4142135623730951)])),
        ("invalid-dup-parts", multipolygon([box(0, 0, 2, 2)], [box(0, 0, 2, 2)]),
         polygon(box(1, 1, 3, 3))),
        ("invalid-hole-outside", "POLYGON((0 0,2 0,2 2,0 2,0 0),(3 3,4 3,4 4,3 4,3 3))",
         polygon(box(1, 1, 5, 5))),
        ("invalid-bowtie-b", polygon(box(0, 0, 4, 4)), polygon([(0, 0), (2, 2), (2, 0), (0, 2)])),
        ("invalid-self-touch", "POLYGON((0 0,4 0,4 4,2 4,2 2,3 3,1 3,2 2,2 4,0 4,0 0))",
         polygon(box(1, 1, 3, 3))),
        ("clip-crossing-long-edge", polygon(box(0, 0, 1, 1)),
         polygon([(-100, 0.5), (100, 0.6), (100, 50), (-100, 50)])),
        ("clip-hole-near-shell", polygon(dense(box(-50, -50, 50, 50), 3.0),
                                         [(-49.999999, -49.999999), (-49.999999, 49.999999),
                                          (49.999999, 49.999999), (49.999999, -49.999999)]),
         polygon(box(-60, -1, -45, 1))),
        ("clip-diff-b-big", polygon(box(0, 0, 1, 1)),
         polygon(dense([(-30, -30), (30, -30), (30, 30), (0.5, 30), (0.5, 0.5), (-30, 0.5)], 0.7))),
        ("clip-small-in-big-hole", polygon(box(0, 0, 3, 3)),
         polygon(dense(box(-50, -50, 50, 50), 5.0), box(-1, -1, 4, 4))),
        # b contains a; an edge from a vertex at 1e20 passes 3 above, 2 right of
        # or 2 left of a, where a crossing taken from the far vertex cancels.
        ("clip-far-vertex-top", polygon(box(0, 0, 1, 1)),
         polygon([(-2, -2), (1e20, -2), (1e20, 1e20), (-2, 1.01)])),
        ("clip-far-vertex-right", polygon(box(0, 0, 1, 1)),
         polygon([(-2, -2), (-2, 1e20), (1e20, 1e20), (1.01, -2)])),
        ("clip-far-vertex-left", polygon(box(0, 0, 1, 1)),
         polygon([(3, -2), (3, 1e20), (-1e20, 1e20), (-0.01, -2)])),
        # Lower-dimensional results.
        ("touch-ring-start", "POLYGON((2 1,2 2,0 2,0 0,2 0,2 1))", polygon(box(2, 0, 4, 2))),
        ("two-corners", multipolygon([box(0, 0, 1, 1)], [box(3, 0, 4, 1)]),
         "POLYGON((1 1,3 1,2 2,1 1))"),
        ("line-and-point", polygon(box(0, 0, 2, 2)),
         multipolygon([box(2, 0, 3, 1)], [[(0, 2), (-1, 3), (-1, 2)]])),
        ("spike-out-covered", SPIKE_OUT, polygon(box(-3, 0, 1, 4))),
        ("spike-out-cross", SPIKE_OUT, polygon(box(-1, 0, 1, 4))),
        ("spike-out-apart", SPIKE_OUT, polygon(box(1, 0, 5, 4))),
        ("spike-in", "POLYGON((0 0,4 0,4 4,0 4,0 2,2 2,0 2,0 0))", polygon(box(1, 0, 3, 4))),
        # Rings collapsed to a horizontal or vertical segment: an operand
        # envelope of zero width.
        ("collapsed-horizontal-covered", COLLAPSED_H, polygon(box(-1, -1, 5, 5))),
        ("collapsed-vertical-covered", COLLAPSED_V, polygon(box(-1, -1, 5, 5))),
        ("collapsed-horizontal-partial", COLLAPSED_H, polygon(box(1, -1, 5, 5))),
        ("collapsed-vertical-partial", COLLAPSED_V, polygon(box(-1, 1, 5, 5))),
        ("collapsed-right-vertical", polygon(box(-1, -1, 5, 5)), COLLAPSED_V),
        # Floating noding rounds a crossing onto a point from which two noded edges cross.
        ("near-collinear-fragments", NEAR_COLLINEAR_A, NEAR_COLLINEAR_B),
    ]
    rng = random.Random(1931)
    for k in range(16):
        a = star(rng, 0, 0, rng.uniform(3, 8), rng.randint(3, 24), rng.choice([0.0, 0.5]))
        b = star(rng, rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(3, 8),
                 rng.randint(3, 24), rng.choice([0.0, 0.5]))
        out.append((f"random-{k}", polygon(a), polygon(b)))
    for k in range(4):
        a = [star(rng, 0, 0, 6, 12, 0.3), star(rng, 0, 0, 2, 8, 0.2)[::-1]]
        b = star(rng, rng.uniform(-3, 3), rng.uniform(-3, 3), 4, 16, 0.5)
        out.append((f"random-holed-{k}", polygon(*a), polygon(b)))
    for k in range(6):
        big = star(rng, 0, 0, 40, 600, 0.05)
        angle = rng.uniform(0, 2 * math.pi)
        x, y = 39 * math.cos(angle), 39 * math.sin(angle)
        small = star(rng, x, y, rng.uniform(0.5, 3), rng.randint(3, 12), rng.choice([0.0, 0.4]))
        pair = (polygon(small), polygon(big)) if k % 2 else (polygon(big), polygon(small))
        out.append((f"random-clip-{k}", *pair))
    return out


def many_members(count: int, empty: set[int], y: float) -> str:
    """A MultiPolygon of `count` members: member k is EMPTY when k is in `empty`, else the unit
    square at x = 2k, y."""
    return "MULTIPOLYGON(" + ",".join(
        "EMPTY" if k in empty else "(" + ring(box(2 * k, y, 2 * k + 1, y + 1)) + ")"
        for k in range(count)) + ")"


def out_of_range_cases() -> list[tuple[str, str | None, str | None]]:
    """Operands with an ordinate of magnitude at least 2^1023, which the engine refuses even
    snap-rounded (`contracts/geometry-overlay.md`) and whose reference answers overflow
    binary64. They stay out of `cases()`, whose answers other oracles regenerate with their own
    geometry oracle."""
    return [
        # b contains a, which lies near 1.4e308; the edge the clipper builds along the clip
        # box's bottom from b's left side spans more than the largest binary64 to its right side.
        ("clip-far-built-edge", "POLYGON((1.3e308 0,1.3e308 1,1.5e308 1,1.5e308 0,1.3e308 0))",
         "POLYGON((-3e307 -1e300,1.7e308 -1e300,1.7e308 1e300,0 1e300,-3e307 1e300,"
         "-3e307 -1e300))"),
    ]


def empty_member_cases() -> list[tuple[str, str | None, str | None]]:
    """MultiPolygons holding EMPTY members (a square and a holed square, an EMPTY member
    first, in the middle or last, or two EMPTY members alone) as either operand of a disjoint
    polygon, an overlapping one and the EMPTY Polygon and MultiPolygon, and two such
    MultiPolygons with disjoint boxes; and MultiPolygons of more than 32 members with EMPTY
    members on both sides of the 32nd, so a warp's walk over a row's parts takes more than one
    batch of 32."""
    square = "(" + ring(box(0, 0, 2, 2)) + ")"
    holed = "(" + ring(box(3, 0, 6, 3)) + "," + ring(list(reversed(box(4, 1, 5, 2)))) + ")"
    far = "(" + ring(box(20, 20, 22, 22)) + ")"
    members = {
        "first": f"MULTIPOLYGON(EMPTY,{square},{holed})",
        "middle": f"MULTIPOLYGON({square},EMPTY,{holed})",
        "last": f"MULTIPOLYGON({square},{holed},EMPTY)",
        "every": "MULTIPOLYGON(EMPTY,EMPTY)",
    }
    others = {
        "disjoint": polygon(box(10, 10, 11, 11)),
        "overlapping": polygon(box(1, 0.5, 4.5, 1.5)),
        "empty-polygon": "POLYGON EMPTY",
        "empty-multi": "MULTIPOLYGON EMPTY",
    }
    out = []
    for where, multi in members.items():
        for kind, other in others.items():
            out.append((f"members-{where}-{kind}", multi, other))
            out.append((f"members-{kind}-{where}", other, multi))
    out.append(("members-both-disjoint", members["first"], f"MULTIPOLYGON({far},EMPTY)"))
    out.append(("members-every-every", members["every"], members["every"]))
    many = many_members(40, {0, 15, 31, 32, 33, 39}, 0)
    many_far = many_members(70, {1, 30, 31, 32, 63, 64, 65, 69}, 10)
    out.append(("members-many-disjoint", many, others["disjoint"]))
    out.append(("members-disjoint-many", others["disjoint"], many))
    out.append(("members-many-both", many, many_far))
    out.append(("members-many-empty-multi", many, others["empty-multi"]))
    return out


def nonfinite_cases() -> list[tuple[str, str | None, str | None]]:
    """Operands with an infinite or NaN ordinate, as WKB hex (WKT spells neither): a unit
    square against a square across its corner with a far triangle beside it, or with a ring
    near the square; `nonfinite-dropped` is the pair without the far ring."""
    def hexed(*polygons: list[list[tuple[float, float]]]) -> str:
        parts = [wkb.polygon([r + r[:1] for r in rings]) for rings in polygons]
        return (parts[0] if len(parts) == 1 else wkb.multi(6, parts)).hex()
    inf, nan = math.inf, math.nan
    unit, across = box(0, 0, 1, 1), box(0.5, 0.5, 3, 3)
    far = {
        "inf": [(1e6, 1e6), (inf, 1e6), (1e6, 2e6)],
        "neg-inf": [(1e6, 1e6), (1e6, -inf), (2e6, 1e6)],
        "nan": [(1e6, 1e6), (nan, 1e6), (2e6, 2e6), (1e6, 2e6)],
    }
    out = [("nonfinite-dropped", hexed([unit]), hexed([across]))]
    for name, ring in far.items():
        out.append((f"nonfinite-far-{name}", hexed([unit]), hexed([across], [ring])))
    out.append(("nonfinite-a-far-inf", hexed([unit], [far["inf"]]), hexed([across])))
    out.append(("nonfinite-near-inf", hexed([unit]),
                hexed([[(0.5, 0.5), (0.5, inf), (3, 3), (3, 0.5)]])))
    out.append(("nonfinite-near-nan", hexed([unit]),
                hexed([[(0.5, 0.5), (0.5, 3), (nan, 2), (3, 3), (3, 0.5)]])))
    return out


def ewkb(column: str) -> str:
    return f"coalesce(encode(ST_AsEWKB({column}, 'NDR'), 'hex'), '')"


def literal(wkt: str | None) -> str:
    return "NULL::geometry" if wkt is None else "'" + wkt + "'::geometry"


SETUP = """
CREATE OR REPLACE FUNCTION pg_temp.overlay(op text, a geometry, b geometry)
RETURNS TABLE (r geometry, failed boolean, state text) LANGUAGE plpgsql AS $$
BEGIN
  BEGIN
    r := CASE op WHEN 'intersection' THEN ST_Intersection(a, b)
                 WHEN 'difference' THEN ST_Difference(a, b)
                 WHEN 'union' THEN ST_Union(a, b)
                 ELSE ST_SymDifference(a, b) END;
    failed := false;
    state := '';
  EXCEPTION WHEN OTHERS THEN
    r := NULL;
    failed := true;
    state := SQLSTATE;
  END;
  RETURN NEXT;
END $$;
"""


OVERLAY_SQL = f"""
WITH c(i, a, b) AS (VALUES {{values}}),
o(op) AS (VALUES {{ops}}),
r AS (SELECT c.i, o.op, c.a, c.b, x.r, x.failed, x.state FROM c CROSS JOIN o,
      LATERAL pg_temp.overlay(o.op, c.a, c.b) x),
parts AS (SELECT r.i, r.op, ST_AsEWKB(ST_Collect(d.geom ORDER BY d.side, d.path), 'NDR') AS w
          FROM r, LATERAL (SELECT 0 AS side, (ST_Dump(r.a)).path, (ST_Dump(r.a)).geom
                           UNION ALL
                           SELECT 1, (ST_Dump(r.b)).path, (ST_Dump(r.b)).geom) d
          GROUP BY r.i, r.op)
SELECT r.i, r.op, {ewkb("r.a")}, {ewkb("r.b")},
       CASE WHEN r.failed THEN 'error' WHEN r.r IS NULL THEN 'null' ELSE 'ok' END,
       {ewkb("CASE WHEN ST_GeometryType(r.r) IN ('ST_Polygon', 'ST_MultiPolygon') THEN r.r "
             "ELSE ST_CollectionExtract(r.r, 3) END")},
       {ewkb("r.r")},
       coalesce(ST_GeometryType(r.r), ''),
       coalesce(encode(float8send(ST_Area(r.r)), 'hex'), ''),
       coalesce(ST_NPoints(r.r)::text, ''),
       coalesce(ST_IsEmpty(r.r)::text, ''),
       coalesce((NOT ST_IsEmpty(r.r) AND
                 ST_GeometryType(r.r) NOT IN ('ST_Polygon', 'ST_MultiPolygon'))::text, ''),
       coalesce((ST_AsEWKB(r.r, 'NDR') IN (ST_AsEWKB(r.a, 'NDR'), ST_AsEWKB(r.b, 'NDR'),
                                           p.w))::text, 'false'),
       r.state
FROM r LEFT JOIN parts p ON p.i = r.i AND p.op = r.op
ORDER BY r.i, array_position(ARRAY{list(OPERATIONS)!r}, r.op);
"""


def case_sql(all_cases: list[tuple[str, str | None, str | None]]) -> str:
    """The SQL that captured `all_cases`."""
    values = ",\n".join(f"({i}, {literal(a)}, {literal(b)})"
                        for i, (_, a, b) in enumerate(all_cases))
    ops = ",".join(f"('{op}')" for op in OPERATIONS)
    return SETUP + OVERLAY_SQL.format(values=values, ops=ops)


def capture_sql() -> str:
    """The SQL that captured both fixtures' rows."""
    return (case_sql(cases() + out_of_range_cases() + empty_member_cases())
            + case_sql(nonfinite_cases()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    main_cases = cases() + out_of_range_cases() + empty_member_cases()
    return check(MANIFEST, GENERATOR, {FIXTURE: main_cases, NONFINITE: nonfinite_cases()},
                 capture_sql, GEOMETRY_FIXTURE_FILES)


if __name__ == "__main__":
    sys.exit(main())
