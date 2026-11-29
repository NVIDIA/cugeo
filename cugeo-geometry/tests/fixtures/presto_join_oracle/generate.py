#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the Presto join oracle (presto_join_oracle.inc) of ST_Within(point, polygon),
ST_Contains(polygon, point), ST_Intersects(point, polygon) and ST_Intersects(polygon, point).

The cugeo-geometry-velox GPU join example (backends/velox/examples/cudf_join.cpp) compares the pairs a
Within and an Intersects join under the Presto profile emit with the outcomes the pinned Presto
coordinator and Velox native CPU worker (the scalar oracle's `PIN`) answered outside the repository on
the SQL of `pair_sql`, for every pair of POINTS and POLYGONS: true, false, NULL, or the worker's user
error, with its message. VALUES forces worker evaluation, and `try` marks the erroring pairs, each then
run alone for its message.

`exact` is an independent exact model of the cuGeo point/region contract
(backends/cuda/contracts/point-region-semantics.md) over the stored coordinates, in rationals:
NULL for a NULL operand; false for an EMPTY operand or a Point with a NaN ordinate; otherwise Within is
true exactly when the Point is interior to the Polygon (not on a closed ring edge, nonzero winding about
the shell, none about a hole) and Intersects is true exactly when it is interior or on a closed ring edge.
DIVERGENCES lists each (predicate, point, polygon) where Presto's outcome differs from the model, with
the outcome the pinned worker recorded and the reason; there cuGeo answers the model's value. `check`
reads presto_join_oracle.inc only and fails unless its cases are POINTS and POLYGONS in order, its
corpus hash is `corpus_sha256()`, its provenance names every pin, its pairs are every (point, polygon)
pair in order, Presto's Within and Contains agree on each and so do its two Intersects orders, each
outcome equals `exact` except on exactly the listed divergences, each of those equals its listed Presto
outcome, and the fixture lists those divergences with that outcome and cuGeo's answer:

    uv run python tests/fixtures/presto_join_oracle/generate.py check
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORACLE = HERE / "presto_join_oracle.inc"
_SPEC = importlib.util.spec_from_file_location("presto_scalar_oracle_generate",
                                               HERE.parent / "presto_scalar_oracle" / "generate.py")
SCALAR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(SCALAR)
PIN = SCALAR.PIN
POINT, POLYGON = SCALAR.POINT, SCALAR.POLYGON
NAN = math.nan
HASH = re.compile(r"^// Corpus SHA-256 ([0-9a-f]{64})\.$", re.M)
CASE = re.compile(r'^    \{"([^"]*)", (nullptr|"[0-9a-f]*")\},$', re.M)
MESSAGE = r'(nullptr|"[^"]*")'
OUTCOME = r"Outcome::(\w+)"
PAIR = re.compile(rf"^    \{{(\d+), (\d+), {', '.join([OUTCOME] * 4)}, {', '.join([MESSAGE] * 4)}\}},$", re.M)
DIVERGENT = re.compile(r'^    \{Predicate::k(Within|Intersects), (\d+), (\d+), Outcome::(\w+), (true|false), "([^"]*)"\},$', re.M)
OUTCOMES = ("kFalse", "kTrue", "kNull", "kError")
PREDICATES = ("Within", "Intersects")


def point(*ordinates: float, srid: int | None = None) -> str:
    code = 1001 if len(ordinates) == 3 else 1
    return (SCALAR.header(code, srid) + struct.pack(f"<{len(ordinates)}d", *ordinates)).hex()


SQUARE = SCALAR.SQUARE
HOLE = SCALAR.HOLE
DISJOINT = ((10.0, 10.0), (12.0, 10.0), (12.0, 12.0), (10.0, 12.0), (10.0, 10.0))
BOWTIE = ((0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0), (0.0, 0.0))
# The square's ring traced twice: every interior Point winds twice about it.
DOUBLED = SQUARE + SQUARE[1:]
# A hole that crosses the square's east edge.
CROSSING_HOLE = ((2.5, 1.5), (2.5, 2.5), (5.0, 2.5), (5.0, 1.5), (2.5, 1.5))

# (name, WKB hex or None for a NULL row), each declared Point.
POINTS = [
    ("inside", point(3.0, 2.0)),
    ("inside_bowtie_lobe", point(0.5, 1.0)),
    ("inside_bowtie_gap", point(1.0, 0.5)),
    ("in_hole", point(1.5, 1.5)),
    ("on_shell_edge", point(2.0, 0.0)),
    ("on_hole_edge", point(1.5, 1.0)),
    ("at_shell_vertex", point(4.0, 3.0)),
    ("at_hole_vertex", point(1.0, 1.0)),
    ("outside", point(5.0, 1.0)),
    ("inside_disjoint", point(11.0, 11.0)),
    ("z_inside", point(3.0, 2.0, 7.0)),
    ("ewkb_srid_4326_inside", point(3.0, 2.0, srid=4326)),
    ("empty_point", point(NAN, NAN)),
    ("nan_point", point(NAN, 1.0)),
    ("null", None),
]
# (name, WKB hex or None for a NULL row), each declared Polygon.
POLYGONS = [
    ("holed_polygon", SCALAR.polygon(3, SQUARE, HOLE)),
    ("cw_polygon", SCALAR.polygon(3, SQUARE[::-1])),
    ("disjoint_polygon", SCALAR.polygon(3, DISJOINT)),
    ("bowtie_polygon", SCALAR.polygon(3, BOWTIE)),
    ("doubled_ring_polygon", SCALAR.polygon(3, DOUBLED)),
    ("hole_crossing_shell_polygon", SCALAR.polygon(3, SQUARE, CROSSING_HOLE)),
    ("zero_area_polygon", SCALAR.polygon(3, ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (0.0, 0.0)))),
    ("empty_polygon", SCALAR.polygon(3)),
    ("null", None),
    ("z_holed_polygon", SCALAR.polygon(1003, tuple((x, y, 7.0) for x, y in SQUARE),
                                       tuple((x, y, 7.0) for x, y in HOLE))),
    ("ewkb_srid_4326_polygon", SCALAR.polygon(3, SQUARE, srid=4326)),
]
ENVELOPED = ("inside", "inside_bowtie_lobe", "inside_bowtie_gap", "in_hole", "on_shell_edge", "on_hole_edge",
             "at_shell_vertex", "at_hole_vertex", "z_inside", "ewkb_srid_4326_inside")
# (predicate, point name, polygon name) -> (Presto's recorded outcome, why it differs from `exact`); a
# Within divergence holds for Contains and an Intersects one for both argument orders. cuGeo's answer
# is `exact`'s. The pinned worker answers Within and Intersects alike on each of these pairs.
DIVERGENCES: dict[tuple[str, str, str], tuple[str, str]] = {
    **{(predicate, name, "doubled_ring_polygon"): ("kFalse", "a Polygon whose ring is traced twice: GEOS locates the Point by "
       "crossing parity and answers false; its winding number is 2, so cuGeo answers true")
       for predicate in PREDICATES
       for name in ("inside", "inside_bowtie_lobe", "inside_bowtie_gap", "in_hole", "on_hole_edge",
                    "at_hole_vertex", "z_inside", "ewkb_srid_4326_inside")},
    **{(predicate, name, "hole_crossing_shell_polygon"): ("kError", "a Polygon whose hole crosses its shell, with the Point inside "
       "its envelope: GEOS raises a TopologyException, a Presto user error; cuGeo answers by the Point's location")
       for predicate in PREDICATES for name in ENVELOPED},
}


def corpus_sha256() -> str:
    """The SHA-256 of POINTS and POLYGONS as canonical JSON, recorded in the oracle."""
    text = json.dumps([[list(case) for case in POINTS], [list(case) for case in POLYGONS]],
                      ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def pair_sql() -> str:
    """The query that evaluated every pair: its point and polygon indexes, then `try` of
    ST_Within(point, polygon), ST_Contains(polygon, point), ST_Intersects(point, polygon) and
    ST_Intersects(polygon, point), NULL where the call raised."""
    source = "(SELECT i, st_geomfrombinary(w) AS g FROM (VALUES {}) t(i, w))"
    return ("SELECT p.i, r.i, try(st_within(p.g, r.g)), try(st_contains(r.g, p.g)), "
            "try(st_intersects(p.g, r.g)), try(st_intersects(r.g, p.g)) "
            f"FROM {source.format(SCALAR.values([c[1] for c in POINTS]))} p "
            f"CROSS JOIN {source.format(SCALAR.values([c[1] for c in POLYGONS]))} r ORDER BY p.i, r.i")


def location(p: tuple[Fraction, Fraction], rings: list[list[tuple[float, float]]]) -> str:
    """'interior', 'boundary' or 'outside': P on a closed edge of any ring is boundary; else interior
    when its nonzero winding number about the shell is nonzero and about every hole is zero."""
    winding = []
    for ring in rings:
        count = 0
        for a, b in zip(ring, ring[1:]):
            (ax, ay), (bx, by) = (map(Fraction, a)), (map(Fraction, b))
            cross = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
            if cross == 0 and min(ax, bx) <= p[0] <= max(ax, bx) and min(ay, by) <= p[1] <= max(ay, by):
                return "boundary"
            if ay <= p[1] < by and cross > 0:
                count += 1
            elif by <= p[1] < ay and cross < 0:
                count -= 1
        winding.append(count)
    return "interior" if winding and winding[0] and not any(winding[1:]) else "outside"


def exact(predicate: str, point_wkb: str | None, polygon_wkb: str | None) -> str:
    """The model's outcome, one of OUTCOMES, of `predicate` (one of PREDICATES) of the Point and the Polygon."""
    if point_wkb is None or polygon_wkb is None:
        return "kNull"
    vertices, rings = SCALAR.xy_rings(point_wkb), SCALAR.xy_rings(polygon_wkb)
    if not vertices or not rings or any(math.isnan(v) for v in vertices[0][0]):
        return "kFalse"
    where = location(tuple(map(Fraction, vertices[0][0])), rings)
    return "kTrue" if where == "interior" or (predicate == "Intersects" and where == "boundary") else "kFalse"


def mismatches(text: str) -> list[str]:
    """Every way the oracle `text` differs from the corpus, `PIN`, `exact` and DIVERGENCES; empty when it
    records them."""
    found = [f"no provenance for {pin}" for pin in PIN.values() if pin not in text]
    hashes = HASH.findall(text)
    if len(hashes) != 1:
        found.append(f"{len(hashes)} corpus hash lines")
    elif hashes[0] != corpus_sha256():
        found.append(f"corpus hash {hashes[0]} is not the hash of the cases")
    cases = [(name, None if data == "nullptr" else data.strip('"')) for name, data in CASE.findall(text)]
    if cases != [tuple(case) for case in POINTS + POLYGONS]:
        found.append("the cases are not POINTS then POLYGONS")
    pairs = PAIR.findall(text)
    if not pairs:
        found.append("no pairs")
    if [(int(i), int(j)) for i, j, *_ in pairs] != [(i, j) for i in range(len(POINTS)) for j in range(len(POLYGONS))]:
        return found + ["the pairs are not every (point, polygon) pair in order"]
    divergent = {}
    for i, j, *cells in pairs:
        outcomes, errors = cells[:4], cells[4:]
        (name, wkb), (region, rwkb) = POINTS[int(i)], POLYGONS[int(j)]
        pair = f"({name}, {region})"
        for first, second, left, right in ((0, 1, "Within", "Contains"), (2, 3, "Intersects", "converse Intersects")):
            if outcomes[first] != outcomes[second]:
                found.append(f"{pair}: {left} {outcomes[first]} and {right} {outcomes[second]} differ")
        for outcome, error in zip(outcomes, errors):
            if outcome not in OUTCOMES:
                found.append(f"{pair}: unknown outcome {outcome}")
            if (outcome == "kError") != (error != "nullptr"):
                found.append(f"{pair}: an error carries its message, and only an error")
        for predicate, outcome in zip(PREDICATES, (outcomes[0], outcomes[2])):
            model = exact(predicate, wkb, rwkb)
            key = (predicate, name, region)
            listed = key in DIVERGENCES
            if (outcome != model) != listed:
                found.append(f"{pair}: {predicate} Presto {outcome}, exact {model}, {'' if listed else 'not '}listed")
            if listed:
                presto, why = DIVERGENCES[key]
                if outcome != presto:
                    found.append(f"{pair}: {predicate} Presto {outcome}, listed divergence records {presto}")
                divergent[(predicate, int(i), int(j))] = (presto, model == "kTrue", why)
    recorded = {(predicate, int(i), int(j)): (presto, answer == "true", why)
                for predicate, i, j, presto, answer, why in DIVERGENT.findall(text)}
    if recorded != divergent:
        found.append(f"divergences {recorded} are not the listed {divergent}")
    return found


def main() -> int:
    if sys.argv[1:] != ["check"]:
        raise SystemExit("usage: generate.py check")
    found = mismatches(ORACLE.read_text(encoding="utf-8"))
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    print(f"Presto join oracle: {len(POINTS)} x {len(POLYGONS)} pairs agree, {len(DIVERGENCES)} divergences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
