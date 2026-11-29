# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked-in Presto scalar oracle (tests/fixtures/presto_scalar_oracle) is the output of its generator's
corpus: every case of generate.CASES appears once, in order, in kRows with its family and WKB; the recorded
corpus hash is the hash of CASES; and the provenance lines name the generator's pinned images and commits.
A fixture with a row removed, a corpus with a case removed, a missing hash and another worker image are
each refused. Each recorded ST_Centroid is checked against an exact model of the input: a Point's is the
Point, bit for bit; a Polygon's lies within the Presto profile's band |got - want| <= 2^-45 S + 2^-510 per
coordinate of the exact area-weighted centroid (of the segments' length-weighted midpoints when the area is
zero), S the row's recorded scale; EMPTY, NULL and a NaN-ordinate Point (which Velox decodes as EMPTY) give
NULL. Each recorded ST_Distance is checked against an exact model of the two inputs, within the same band
with S the pair's recorded scale, and symmetric; a distance row with its NULL flipped, one removed and one
with another scale are each refused.
"""

from __future__ import annotations

import importlib.util
import math
import re
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "tests/fixtures/presto_scalar_oracle"

CENTROID = re.compile(r'^    \{"([^"]*)", .*, (true|false), (\S+), (\S+), (\S+)\},$', re.M)
DISTANCE = re.compile(r"^    \{(\d+), (\d+), (true|false), (\S+), (\S+)\},$", re.M)


def exact_centroid(rings: list[list[tuple[float, float]]]) -> tuple[float, float] | None:
    """The centroid of a Point (its vertex) or Polygon (shell minus holes, area-weighted in exact rationals;
    the length-weighted segment midpoints when the area is zero), None for EMPTY or a NaN ordinate."""
    if not rings or any(math.isnan(v) for ring in rings for vertex in ring for v in vertex):
        return None
    if len(rings[0]) == 1:
        return rings[0][0]
    area, mx, my = Fraction(0), Fraction(0), Fraction(0)
    for index, ring in enumerate(rings):
        a = x = y = Fraction(0)
        for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
            cross = Fraction(x0) * Fraction(y1) - Fraction(x1) * Fraction(y0)
            a, x, y = a + cross, x + cross * (Fraction(x0) + Fraction(x1)), y + cross * (Fraction(y0) + Fraction(y1))
        sign = (1 if index == 0 else -1) * (1 if a >= 0 else -1)
        area, mx, my = area + sign * a, mx + sign * x, my + sign * y
    if area:
        return float(mx / (3 * area)), float(my / (3 * area))
    segments = [(math.dist(p, q), p, q) for ring in rings for p, q in zip(ring, ring[1:])]
    length = sum(d for d, _, _ in segments)
    return tuple(sum(d * (p[k] + q[k]) / 2 for d, p, q in segments) / length for k in (0, 1))


def segments(rings: list[list[tuple[float, float]]]) -> list[tuple[tuple[Fraction, ...], tuple[Fraction, ...]]]:
    """The closed segments of a Point (one degenerate segment) or Polygon (every ring's edges), exact."""
    exact = [[(Fraction(x), Fraction(y)) for x, y in ring] for ring in rings]
    if len(exact[0]) == 1:
        return [(exact[0][0], exact[0][0])]
    return [(p, q) for ring in exact for p, q in zip(ring, ring[1:])]


def orientation(p, q, r) -> int:
    value = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (value > 0) - (value < 0)


def on_segment(p, a, b) -> bool:
    return (orientation(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def meet(a, b) -> bool:
    """Whether the closed segments a and b share a point."""
    (p, q), (r, t) = a, b
    if any(on_segment(*args) for args in ((p, r, t), (q, r, t), (r, p, q), (t, p, q))):
        return True
    return orientation(p, q, r) * orientation(p, q, t) < 0 and orientation(r, t, p) * orientation(r, t, q) < 0


def inside(point, rings) -> bool:
    """Whether a point lies in a Polygon's region by the even-odd rule over all rings, boundary included."""
    crossings = 0
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
            if on_segment(point, (x0, y0), (x1, y1)):
                return True
            if (y0 > point[1]) != (y1 > point[1]) and point[0] < x0 + (point[1] - y0) * (x1 - x0) / (y1 - y0):
                crossings += 1
    return crossings % 2 == 1


def segment_distance_squared(a, b) -> Fraction:
    """The exact squared distance between two disjoint closed segments: the least over each endpoint to the
    other segment."""
    def to_point(p, s) -> Fraction:
        (x0, y0), (x1, y1) = s
        dx, dy = x1 - x0, y1 - y0
        length = dx * dx + dy * dy
        t = 0 if length == 0 else max(Fraction(0), min(Fraction(1), ((p[0] - x0) * dx + (p[1] - y0) * dy) / length))
        return (p[0] - (x0 + t * dx)) ** 2 + (p[1] - (y0 + t * dy)) ** 2
    return min([to_point(p, b) for p in a] + [to_point(p, a) for p in b])


def exact_distance(left: list, right: list) -> float | None:
    """The distance of two Points or Polygons given as their XY rings: 0 where they share a point, else the
    least distance between their segments; None when either is EMPTY."""
    if not left or not right:
        return None
    exact = [[[(Fraction(x), Fraction(y)) for x, y in ring] for ring in rings] for rings in (left, right)]
    a, b = (segments(rings) for rings in (left, right))
    for (one, other), rings in (((a, b), exact[1]), ((b, a), exact[0])):
        if len(rings[0]) > 1 and any(inside(p, rings) for p, _ in one):
            return 0.0
    if any(meet(x, y) for x in a for y in b):
        return 0.0
    return math.sqrt(min(segment_distance_squared(x, y) for x in a for y in b))


def load_generator():
    spec = importlib.util.spec_from_file_location("presto_scalar_oracle_generate", ORACLE / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrestoScalarOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generate = load_generator()
        self.text = (ORACLE / "presto_scalar_oracle.inc").read_text(encoding="utf-8")

    def check(self, text: str, cases: list | None = None) -> list[str]:
        return self.generate.mismatches(text, self.generate.CASES if cases is None else cases)

    def test_the_checked_in_oracle_is_the_generators_corpus(self) -> None:
        self.assertEqual(self.check(self.text), [])
        self.assertEqual(len(self.generate.ROW.findall(self.text)), len(self.generate.CASES))

    def test_a_fixture_with_a_row_removed_is_refused(self) -> None:
        lines = self.text.splitlines(keepends=True)
        for name, *_ in self.generate.CASES:
            with self.subTest(case=name):
                row = next(i for i, line in enumerate(lines) if line.startswith(f'    {{"{name}", '))
                found = self.check("".join(lines[:row] + lines[row + 1:]))
                self.assertTrue(any("are not the cases" in m for m in found), found)

    def test_a_corpus_with_a_case_removed_is_refused(self) -> None:
        found = self.check(self.text, self.generate.CASES[:-1])
        self.assertTrue(any("is not the hash" in m for m in found), found)
        self.assertTrue(any("are not the cases" in m for m in found), found)

    def test_each_centroid_is_the_exact_models_within_the_band(self) -> None:
        recorded = {name: (present == "true", float.fromhex(x), float.fromhex(y), float.fromhex(s))
                    for name, present, x, y, s in CENTROID.findall(self.text)}
        self.assertEqual(list(recorded), [case[0] for case in self.generate.CASES])
        for name, family, data in self.generate.CASES:
            with self.subTest(case=name):
                present, x, y, s = recorded[name]
                self.assertEqual(s, self.generate.scale(data))
                want = exact_centroid(self.generate.xy_rings(data)) if data else None
                self.assertEqual(present, want is not None)
                if want is None:
                    continue
                if family == self.generate.POINT:
                    self.assertEqual((x.hex(), y.hex()), (want[0].hex(), want[1].hex()))
                band = 2.0 ** -45 * s + 2.0 ** -510
                self.assertLessEqual(abs(x - want[0]), band)
                self.assertLessEqual(abs(y - want[1]), band)

    def distance_rows(self) -> dict[tuple[int, int], tuple[bool, float, float]]:
        return {(int(i), int(j)): (present == "true", float.fromhex(d), float.fromhex(s))
                for i, j, present, d, s in DISTANCE.findall(self.text)}

    def test_each_distance_is_the_exact_models_within_the_band_and_symmetric(self) -> None:
        recorded = self.distance_rows()
        cases = self.generate.CASES
        self.assertEqual(len(recorded), len(cases) ** 2)
        for i, (left, _, left_data) in enumerate(cases):
            for j, (right, _, right_data) in enumerate(cases):
                with self.subTest(left=left, right=right):
                    present, got, s = recorded[(i, j)]
                    self.assertEqual(recorded[(j, i)][:2], (present, got))
                    rings = [[] if self.generate.decodes_empty(data) else self.generate.xy_rings(data)
                             for data in (left_data, right_data)]
                    want = exact_distance(*rings)
                    self.assertEqual(present, want is not None)
                    if want is not None:
                        self.assertLessEqual(abs(got - want), 2.0 ** -45 * s + 2.0 ** -510)

    def test_a_distance_row_removed_flipped_or_rescaled_is_refused(self) -> None:
        lines = self.text.splitlines(keepends=True)
        rows = [i for i, line in enumerate(lines) if DISTANCE.match(line.rstrip("\n"))]
        first_present = next(i for i in rows if ", true, " in lines[i])
        removed = "".join(lines[:rows[0]] + lines[rows[0] + 1:])
        flipped = "".join(lines[:first_present] + [lines[first_present].replace(", true, ", ", false, ")]
                          + lines[first_present + 1:])
        scale = lines[rows[0]].rstrip("\n").rsplit(", ", 1)[1].removesuffix("},")
        rescaled = "".join(lines[:rows[0]] + [lines[rows[0]].replace(scale, "0x1.8000000000000p+9")]
                           + lines[rows[0] + 1:])
        for name, text in (("removed", removed), ("flipped", flipped), ("rescaled", rescaled)):
            with self.subTest(name):
                self.assertTrue(any("distance rows" in m for m in self.check(text)), name)

    def test_a_missing_hash_or_another_image_is_refused(self) -> None:
        self.assertIn("0 corpus hash lines", self.check(self.generate.HASH.sub("", self.text)))
        worker = self.generate.PIN["worker"]
        other = self.text.replace(worker, "sha256:" + "0" * 64)
        self.assertIn(f"no provenance for {worker}", self.check(other))
        self.assertIn("no rows", self.check(self.generate.ROW.sub("", self.text), []))


if __name__ == "__main__":
    unittest.main()
