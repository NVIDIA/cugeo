# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/geometry_hull_oracle.py without the reference: the exact convex hull model, the
test of whether a reference answer is a convex hull, the generator's routing of each case, and
every expected row of the fixture against the definition of the convex hull.

`Definition` reads each case's input points with its own parser and checks the expected row with
exact rational arithmetic, sharing no code with the tool's model or hull test: the vertices are
input points, each the first occurrence of its value; one distinct point is a Point and two a
LineString in input order; collinear points are a LineString from the lowest (least Y, then
least X) to the far end with every point on it; any other set is a closed ring of distinct
vertices, starting at the lowest input point, turning strictly clockwise at every vertex, with
every input point on or to the right of every edge.

The routing tests rebuild the fixture from the reference answers it records (PostGIS's hull of a
`postgis` row, the recorded answer of a `defect` row) through `rows`, so they check the committed
fixture is what the routing rules give from those answers, that a case kept from the reference
keeps the model's hull, and that a reference answer that is a convex hull in another vertex order
than the model's stops the check.
"""

from __future__ import annotations

import importlib.util
import re
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("geometry_hull_oracle",
                                              ROOT / "tools/geometry_hull_oracle.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

M = 1.7976931348623157e308


def fixture() -> list[list[str]]:
    lines = TOOL.FIXTURE.read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines[1:]]


class ExactModel(unittest.TestCase):
    def test_hulls_in_postgis_form(self):
        cases = {
            "POINT(-0 -0)": [(-0.0, -0.0)],
            "MULTIPOINT((5 5),(0 0),(5 5))": [(5.0, 5.0), (0.0, 0.0)],
            "MULTIPOINT((-0 0),(0 0),(1 1))": [(-0.0, 0.0), (1.0, 1.0)],
            "LINESTRING(0 5,5 0,2 3)": [(5.0, 0.0), (0.0, 5.0)],
            "MULTIPOINT((3 0),(1 5),(0 0))": [(0.0, 0.0), (1.0, 5.0), (3.0, 0.0), (0.0, 0.0)],
            "POLYGON((0 0,10 0,10 10,0 10,0 0),(20 20,21 20,21 21,20 20))":
                [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0), (0.0, 0.0)],
            "MULTIPOLYGON(((0 0,1 0,1 1,0 0),(5 5,6 5,6 6,5 5)))":
                [(0.0, 0.0), (6.0, 6.0), (6.0, 5.0), (1.0, 0.0), (0.0, 0.0)],
            "MULTIPOINT((0 0),(2e-323 0),(0 2e-323))":
                [(0.0, 0.0), (0.0, 2e-323), (2e-323, 0.0), (0.0, 0.0)],
            f"MULTIPOINT(({-M!r} 0),({M!r} 0),({M!r} {M!r}))":
                [(-M, 0.0), (M, M), (M, 0.0), (-M, 0.0)],
            "LINESTRING(0 0,1 1,2 2.0000000000000004,3 3)":
                [(0.0, 0.0), (2.0, 2.0000000000000004), (3.0, 3.0), (0.0, 0.0)],
            "MULTIPOINT(EMPTY,EMPTY)": None,
            "POLYGON M EMPTY": None,
        }
        for wkt, hull in cases.items():
            with self.subTest(wkt=wkt):
                got = TOOL.model(wkt)
                self.assertEqual(got, hull)
                if got:
                    self.assertEqual([repr(x) + repr(y) for x, y in got],
                                     [repr(x) + repr(y) for x, y in hull])

    def test_every_expected_row_with_a_point_is_the_model_hull(self):
        rows = fixture()
        self.assertEqual([(r[0], r[1]) for r in rows], TOOL.CASES)
        modelled = 0
        for name, wkt, *expected, reference, _ in rows:
            hull = TOOL.model(wkt)
            if hull is None:
                self.assertEqual(reference, "postgis", name)
                continue
            modelled += 1
            self.assertEqual(expected, TOOL.row(hull), name)
        self.assertGreaterEqual(modelled, 40)


class ConvexHullTest(unittest.TestCase):
    def test_another_form_of_the_hull_is_a_hull(self):
        hull = TOOL.model("MULTIPOINT((0 0),(4 0),(4 4),(0 4),(2 2))")
        for answer in (
                ["ST_Polygon", "f", "1", "0.0 0.0,4.0 0.0,4.0 4.0,0.0 4.0,0.0 0.0"],
                ["ST_Polygon", "f", "1", "4.0 4.0,4.0 0.0,0.0 0.0,0.0 4.0,4.0 4.0"],
                ["ST_Polygon", "f", "1", "0.0 0.0,0.0 4.0,4.0 4.0,4.0 2.0,4.0 0.0,0.0 0.0"]):
            with self.subTest(answer=answer[3]):
                self.assertTrue(TOOL.is_hull(answer, hull))
        line = TOOL.model("LINESTRING(0 0,2 2,1 1)")
        self.assertTrue(TOOL.is_hull(["ST_LineString", "f", "1", "2.0 2.0,1.0 1.0,0.0 0.0"], line))

    def test_reference_defects_are_not_hulls(self):
        hull = TOOL.model("MULTIPOINT((0 0),(4 0),(4 4),(0 4),(1 2))")
        for answer in (
                ["ST_Polygon", "f", "1", "0.0 0.0,4.0 4.0,4.0 0.0,0.0 4.0,0.0 0.0"],
                ["ST_Polygon", "f", "1", "0.0 0.0,0.0 4.0,1.0 2.0,4.0 4.0,4.0 0.0,0.0 0.0"],
                ["ST_Polygon", "f", "1", "0.0 0.0,0.0 4.0,4.0 4.0,0.0 0.0"],
                ["ST_LineString", "f", "1", "0.0 0.0,4.0 4.0"],
                ["ST_Point", "f", "1", "0.0 0.0"]):
            with self.subTest(answer=answer[3]):
                self.assertFalse(TOOL.is_hull(answer, hull))
        spike = ["ST_Polygon", "f", "1", "0.0 0.0,0.0 8.0,0.0 4.0,4.0 4.0,4.0 0.0,0.0 0.0"]
        self.assertFalse(TOOL.is_hull(spike, TOOL.model(
            "MULTIPOINT((0 0),(4 0),(4 4),(0 4),(2 2))")))
        line = TOOL.model("LINESTRING(0 0,2 2,1 1)")
        self.assertFalse(TOOL.is_hull(["ST_LineString", "f", "1", "0.0 0.0,3.0 3.0,2.0 2.0"], line))
        self.assertFalse(TOOL.is_hull(["ST_Polygon", "f", "1", "0.0 0.0,2.0 2.0,1.0 1.0,0.0 0.0"],
                                      line))

    def test_every_recorded_defect_is_not_a_hull(self):
        defects = [r for r in fixture() if r[7] == "defect"]
        self.assertGreaterEqual(len(defects), 6)
        for name, wkt, *_, postgis in defects:
            with self.subTest(case=name):
                answer = postgis.split("/")
                self.assertFalse(TOOL.is_hull(answer, TOOL.model(wkt)))


def input_points(wkt: str) -> list[tuple[float, float]]:
    """The XY points a case's hull reads, in input order: a Polygon's shell, else every
    parenthesized coordinate list (M and EMPTY members dropped)."""
    groups = re.findall(r"\(([^()]*)\)", wkt)
    if wkt.upper().startswith("POLYGON"):
        groups = groups[:1]
    out = []
    for group in groups:
        for point in group.split(","):
            if point.strip().upper() == "EMPTY":
                continue
            x, y, *_ = point.split()
            out.append((float(x), float(y)))
    return out


def turn(a, b, c) -> int:
    d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (d > 0) - (d < 0)


def definition_failure(wkt: str, kind: str, listed: str) -> str | None:
    """Why the hull row (`type`, `member_sequences`) is not the convex hull of `wkt` in
    PostGIS's form, or None when it is."""
    given = input_points(wkt)
    value = [(Fraction(x), Fraction(y)) for x, y in given]
    first: dict[tuple[Fraction, Fraction], str] = {}
    for point, exact in zip(given, value):
        first.setdefault(exact, f"{point[0]!r} {point[1]!r}")
    hull = listed.split(",")
    for vertex in hull:
        exact = tuple(Fraction(float(t)) for t in vertex.split())
        if first.get(exact) != vertex:
            return f"{vertex} is not the first occurrence of an input point"
    vertices = [tuple(Fraction(float(t)) for t in v.split()) for v in hull]
    distinct = list(first)
    lowest = min(distinct, key=lambda p: (p[1], p[0]))
    if len(distinct) == 1:
        return None if kind == "ST_Point" and vertices == distinct else "not the one point"
    if len(distinct) == 2:
        return None if kind == "ST_LineString" and vertices == distinct else \
            "not the two points in input order"
    if all(turn(distinct[0], distinct[1], p) == 0 for p in distinct):
        far = max(distinct, key=lambda p: (p[1], p[0]))
        return None if kind == "ST_LineString" and vertices == [lowest, far] else \
            "not the collinear points from the lowest to the far end"
    if kind != "ST_Polygon" or len(vertices) < 4 or vertices[0] != vertices[-1]:
        return "not a closed ring"
    ring = vertices[:-1]
    if len(set(ring)) != len(ring) or ring[0] != lowest:
        return "repeats a vertex or does not start at the lowest point"
    n = len(ring)
    if any(turn(ring[i - 1], ring[i], ring[(i + 1) % n]) >= 0 for i in range(n)):
        return "does not turn strictly clockwise at every vertex"
    if any(turn(ring[i], ring[(i + 1) % n], p) > 0 for i in range(n) for p in distinct):
        return "leaves an input point outside an edge"
    return None


class Definition(unittest.TestCase):
    def test_the_check_rejects_what_is_not_the_hull(self):
        square = "MULTIPOINT((0 0),(4 0),(4 4),(0 4),(2 2),(4 2))"
        self.assertIsNone(definition_failure(
            square, "ST_Polygon", "0.0 0.0,0.0 4.0,4.0 4.0,4.0 0.0,0.0 0.0"))
        for kind, listed in (
                ("ST_Polygon", "0.0 0.0,4.0 0.0,4.0 4.0,0.0 4.0,0.0 0.0"),
                ("ST_Polygon", "0.0 4.0,4.0 4.0,4.0 0.0,0.0 0.0,0.0 4.0"),
                ("ST_Polygon", "0.0 0.0,0.0 4.0,4.0 4.0,4.0 2.0,4.0 0.0,0.0 0.0"),
                ("ST_Polygon", "0.0 0.0,0.0 4.0,4.0 4.0,4.0 0.0,0.0 0.0,0.0 4.0,4.0 4.0,4.0 0.0,"
                               "0.0 0.0"),
                ("ST_Polygon", "0.0 0.0,0.0 8.0,0.0 4.0,4.0 4.0,4.0 0.0,0.0 0.0"),
                ("ST_Polygon", "0.0 0.0,0.0 4.0,4.0 4.0,0.0 0.0"),
                ("ST_Polygon", "0.0 0.0,0.0 4.0,2.0 2.0,4.0 4.0,4.0 0.0,0.0 0.0")):
            with self.subTest(listed=listed):
                self.assertIsNotNone(definition_failure(square, kind, listed))
        self.assertIsNotNone(definition_failure(
            "MULTIPOINT((0 0),(-0 1),(1 0))", "ST_Polygon", "0.0 0.0,0.0 1.0,1.0 0.0,0.0 0.0"))
        self.assertIsNotNone(definition_failure(
            "MULTIPOINT((2 2),(0 0),(1 1))", "ST_LineString", "2.0 2.0,0.0 0.0"))
        self.assertIsNotNone(definition_failure(
            "MULTIPOINT((5 5),(0 0))", "ST_LineString", "0.0 0.0,5.0 5.0"))

    def test_every_expected_row_with_a_point_is_the_convex_hull(self):
        checked = {"postgis": 0, "defect": 0, "crashes": 0}
        for name, wkt, kind, empty, count, listed, _, reference, _ in fixture():
            if not input_points(wkt):
                self.assertEqual(empty, "t", name)
                continue
            with self.subTest(case=name):
                self.assertEqual((empty, count), ("f", "1"))
                self.assertIsNone(definition_failure(wkt, kind, listed))
                checked[reference] += 1
        self.assertGreaterEqual(checked["postgis"], 40)
        self.assertGreaterEqual(checked["defect"], 6)
        self.assertGreaterEqual(checked["crashes"], 1)

    def test_every_recorded_defect_fails_the_definition(self):
        defects = [r for r in fixture() if r[7] == "defect"]
        self.assertGreaterEqual(len(defects), 6)
        for name, wkt, *_, postgis in defects:
            with self.subTest(case=name):
                kind, _, _, listed = postgis.split("/")
                self.assertIsNotNone(definition_failure(wkt, kind, listed))


class Routing(unittest.TestCase):
    def test_recorded_answers_rebuild_the_fixture(self):
        self.assertEqual(TOOL.rows(TOOL.recorded()),
                         TOOL.FIXTURE.read_text(encoding="utf-8").splitlines())

    def test_a_case_kept_from_the_reference_keeps_the_model_hull(self):
        self.assertTrue(TOOL.CRASHES)
        answers = TOOL.recorded()
        for name in TOOL.CRASHES:
            self.assertNotIn(name, answers)
        rows = {line.split("\t")[0]: line.split("\t") for line in TOOL.rows(answers)[1:]}
        for name in TOOL.CRASHES:
            self.assertEqual(rows[name][2:], [*TOOL.row(TOOL.model(dict(TOOL.CASES)[name])),
                                              "crashes", "-"])

    def test_a_non_hull_answer_is_recorded_as_a_defect(self):
        answers = TOOL.recorded()
        answers["multipoint-triangle"] = ["ST_LineString", "f", "1", "-1.0 0.0,1.0 0.0", "0"]
        rows = {line.split("\t")[0]: line.split("\t") for line in TOOL.rows(answers)[1:]}
        self.assertEqual(rows["multipoint-triangle"][2:9],
                         [*TOOL.row(TOOL.model(dict(TOOL.CASES)["multipoint-triangle"])),
                          "defect", "ST_LineString/f/1/-1.0 0.0,1.0 0.0"])

    def test_a_hull_in_another_form_stops_the_check(self):
        answers = TOOL.recorded()
        answers["multipoint-triangle"] = ["ST_Polygon", "f", "1",
                                          "-1.0 0.0,1.0 0.0,0.0 1.0,-1.0 0.0", "0"]
        with self.assertRaises(SystemExit) as stopped:
            TOOL.rows(answers)
        self.assertIn("multipoint-triangle", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
