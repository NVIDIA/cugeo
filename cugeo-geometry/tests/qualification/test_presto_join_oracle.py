# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked-in Presto join oracle (tests/fixtures/presto_join_oracle) holds its generator's corpus and
Presto's outcome of ST_Within(point, polygon), ST_Contains(polygon, point) and ST_Intersects in both argument
orders for every pair: `check` passes on it, and refuses a fixture with a pair removed, an outcome flipped,
a predicate and its converse disagreeing, an error without its message, a divergence not listed, a divergent
pair whose Presto outcome is not the listed one (with or without cuGeo's listed answer changed too), a corpus
with a case removed, a missing hash and another worker image. The exact model locates hand-placed Points by
the point/region contract: interior, hole, shell and hole edges and vertices, a self-crossing ring's lobes,
and a ring traced twice, and answers Within for the interior and Intersects for the interior and the edges.
"""

from __future__ import annotations

import importlib.util
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "tests/fixtures/presto_join_oracle"
WITHIN, CONTAINS, INTERSECTS, CONVERSE = range(4)


def load_generator():
    spec = importlib.util.spec_from_file_location("presto_join_oracle_generate", ORACLE / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrestoJoinOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generate = load_generator()
        self.text = (ORACLE / "presto_join_oracle.inc").read_text(encoding="utf-8")
        self.lines = self.text.splitlines(keepends=True)

    def pair_line(self, point: str, polygon: str) -> int:
        i = [name for name, _ in self.generate.POINTS].index(point)
        j = [name for name, _ in self.generate.POLYGONS].index(polygon)
        return next(k for k, line in enumerate(self.lines) if line.startswith(f"    {{{i}, {j}, Outcome::"))

    def with_pair(self, point: str, polygon: str, outcomes: dict[int, str] | None = None,
                  errors: dict[int, str] | None = None) -> list[str]:
        """The oracle's lines with the pair's outcome cells (by predicate index) and error cells replaced."""
        k = self.pair_line(point, polygon)
        i, j, *cells = self.generate.PAIR.match(self.lines[k]).groups()
        for cell, outcome in (outcomes or {}).items():
            cells[cell] = outcome
        for cell, error in (errors or {}).items():
            cells[4 + cell] = error
        line = f"    {{{i}, {j}, " + ", ".join(f"Outcome::{c}" for c in cells[:4]) + ", " + ", ".join(cells[4:]) + "},\n"
        return self.lines[:k] + [line] + self.lines[k + 1:]

    def edited(self, point: str, polygon: str, outcomes: dict[int, str] | None = None,
               errors: dict[int, str] | None = None) -> list[str]:
        return self.generate.mismatches("".join(self.with_pair(point, polygon, outcomes, errors)))

    def cell(self, point: str, polygon: str, index: int) -> str:
        return self.generate.PAIR.match(self.lines[self.pair_line(point, polygon)]).groups()[2 + index]

    def test_the_checked_in_oracle_is_the_generators_corpus_and_agrees_with_the_model(self) -> None:
        self.assertEqual(self.generate.mismatches(self.text), [])
        pairs = self.generate.PAIR.findall(self.text)
        self.assertEqual(len(pairs), len(self.generate.POINTS) * len(self.generate.POLYGONS))
        for predicate, cell in (("Within", WITHIN), ("Intersects", INTERSECTS)):
            outcomes = {cells[cell] for _, _, *cells in pairs}
            self.assertEqual(outcomes, set(self.generate.OUTCOMES), f"the corpus reaches every {predicate} outcome")

    def test_a_removed_pair_or_a_flipped_outcome_is_refused(self) -> None:
        k = self.pair_line("on_shell_edge", "holed_polygon")
        found = self.generate.mismatches("".join(self.lines[:k] + self.lines[k + 1:]))
        self.assertIn("the pairs are not every (point, polygon) pair in order", found)
        for point, polygon, cell, new in [
            ("inside", "holed_polygon", WITHIN, "kFalse"),
            ("on_shell_edge", "holed_polygon", WITHIN, "kTrue"),
            ("in_hole", "holed_polygon", WITHIN, "kNull"),
            ("inside", "holed_polygon", INTERSECTS, "kFalse"),
            ("on_shell_edge", "holed_polygon", INTERSECTS, "kFalse"),
            ("at_hole_vertex", "holed_polygon", INTERSECTS, "kFalse"),
            ("in_hole", "holed_polygon", INTERSECTS, "kTrue"),
            ("null", "holed_polygon", INTERSECTS, "kFalse"),
        ]:
            predicate = "Within" if cell == WITHIN else "Intersects"
            with self.subTest(pair=(point, polygon), predicate=predicate):
                # Flip both orders of the predicate so only the model and the listing can refuse it.
                both = {cell: new, cell + 1: new}
                found = self.edited(point, polygon, both)
                self.assertTrue(any(m.startswith(f"({point}, {polygon}): {predicate} Presto") for m in found), found)

    def test_disagreeing_orders_an_unexplained_error_and_an_unlisted_divergence_are_refused(self) -> None:
        found = self.edited("inside", "cw_polygon", {CONTAINS: "kFalse"})
        self.assertIn("(inside, cw_polygon): Within kTrue and Contains kFalse differ", found)
        found = self.edited("inside", "cw_polygon", {CONVERSE: "kFalse"})
        self.assertIn("(inside, cw_polygon): Intersects kTrue and converse Intersects kFalse differ", found)
        found = self.edited("inside", "hole_crossing_shell_polygon", errors={WITHIN: "nullptr"})
        self.assertIn("(inside, hole_crossing_shell_polygon): an error carries its message, and only an error", found)
        found = self.edited("inside", "cw_polygon", errors={INTERSECTS: '"not an error"'})
        self.assertIn("(inside, cw_polygon): an error carries its message, and only an error", found)
        divergences = dict(self.generate.DIVERGENCES)
        del divergences[("Within", "inside", "doubled_ring_polygon")]
        with mock.patch.object(self.generate, "DIVERGENCES", divergences):
            found = self.generate.mismatches(self.text)
        self.assertIn("(inside, doubled_ring_polygon): Within Presto kFalse, exact kTrue, not listed", found)
        divergences = dict(self.generate.DIVERGENCES)
        del divergences[("Intersects", "on_shell_edge", "hole_crossing_shell_polygon")]
        with mock.patch.object(self.generate, "DIVERGENCES", divergences):
            found = self.generate.mismatches(self.text)
        self.assertIn("(on_shell_edge, hole_crossing_shell_polygon): Intersects Presto kError, exact kTrue, not listed", found)

    def divergence_line(self, predicate: str, point: str, polygon: str) -> int:
        i = [name for name, _ in self.generate.POINTS].index(point)
        j = [name for name, _ in self.generate.POLYGONS].index(polygon)
        return next(k for k, line in enumerate(self.lines)
                    if self.generate.DIVERGENT.match(line) and line.startswith(f"    {{Predicate::k{predicate}, {i}, {j}, "))

    def test_a_divergent_pair_with_another_presto_outcome_is_refused(self) -> None:
        for predicate, cells, point, polygon, recorded in [
            ("Within", (WITHIN, CONTAINS), "inside", "doubled_ring_polygon", "kFalse"),
            ("Within", (WITHIN, CONTAINS), "inside", "hole_crossing_shell_polygon", "kError"),
            ("Intersects", (INTERSECTS, CONVERSE), "inside", "doubled_ring_polygon", "kFalse"),
            ("Intersects", (INTERSECTS, CONVERSE), "on_shell_edge", "hole_crossing_shell_polygon", "kError"),
        ]:
            other = "kNull" if recorded == "kFalse" else "kFalse"
            with self.subTest(predicate=predicate, pair=(point, polygon)):
                self.assertEqual({self.cell(point, polygon, cell) for cell in cells}, {recorded})
                lines = self.with_pair(point, polygon, dict.fromkeys(cells, other), dict.fromkeys(cells, "nullptr"))
                found = self.generate.mismatches("".join(lines))
                want = f"({point}, {polygon}): {predicate} Presto {other}, listed divergence records {recorded}"
                self.assertIn(want, found)
                # Corrupting the listing's Presto outcome and cuGeo's answer with it is refused too.
                d = self.divergence_line(predicate, point, polygon)
                cugeo = "true" if self.generate.exact(predicate, *self.case(point, polygon)) == "kTrue" else "false"
                flipped = "false" if cugeo == "true" else "true"
                lines[d] = lines[d].replace(f"Outcome::{recorded}, {cugeo},", f"Outcome::{other}, {flipped},")
                self.assertNotEqual(lines[d], self.lines[d])
                found = self.generate.mismatches("".join(lines))
                self.assertIn(want, found)
                self.assertTrue(any(m.startswith("divergences ") for m in found), found)

    def case(self, point: str, polygon: str) -> tuple[str | None, str | None]:
        return (dict(self.generate.POINTS)[point], dict(self.generate.POLYGONS)[polygon])

    def test_a_corpus_with_a_case_removed_a_missing_hash_or_another_image_is_refused(self) -> None:
        with mock.patch.object(self.generate, "POINTS", self.generate.POINTS[:-1]):
            found = self.generate.mismatches(self.text)
        self.assertTrue(any("is not the hash" in m for m in found), found)
        self.assertIn("the cases are not POINTS then POLYGONS", found)
        self.assertIn("0 corpus hash lines", self.generate.mismatches(self.generate.HASH.sub("", self.text)))
        worker = self.generate.PIN["worker"]
        self.assertIn(f"no provenance for {worker}",
                      self.generate.mismatches(self.text.replace(worker, "sha256:" + "0" * 64)))

    def test_the_model_locates_points_by_the_point_region_contract(self) -> None:
        square, hole = [list(self.generate.SQUARE)], [list(self.generate.SQUARE), list(self.generate.HOLE)]
        for p, rings, want in [
            ((3, 2), hole, "interior"),
            ((1.5, 1.5), hole, "outside"),
            ((1.5, 1), hole, "boundary"),
            ((1, 1), hole, "boundary"),
            ((4, 3), square, "boundary"),
            ((2, 0), square, "boundary"),
            ((5, 1), square, "outside"),
            ((0.5, 1), [list(self.generate.BOWTIE)], "interior"),
            ((1, 0.5), [list(self.generate.BOWTIE)], "outside"),
            ((1, 1), [list(self.generate.BOWTIE)], "boundary"),
            ((1, 0.5), [list(self.generate.DOUBLED)], "interior"),
        ]:
            with self.subTest(p=p, rings=len(rings)):
                self.assertEqual(self.generate.location(tuple(map(Fraction, p)), rings), want)

    def test_the_model_answers_within_for_the_interior_and_intersects_for_the_interior_and_the_edges(self) -> None:
        points, polygons = dict(self.generate.POINTS), dict(self.generate.POLYGONS)
        for point, polygon, within, intersects in [
            ("inside", "holed_polygon", "kTrue", "kTrue"),
            ("on_shell_edge", "holed_polygon", "kFalse", "kTrue"),
            ("at_shell_vertex", "holed_polygon", "kFalse", "kTrue"),
            ("on_hole_edge", "holed_polygon", "kFalse", "kTrue"),
            ("at_hole_vertex", "holed_polygon", "kFalse", "kTrue"),
            ("in_hole", "holed_polygon", "kFalse", "kFalse"),
            ("outside", "holed_polygon", "kFalse", "kFalse"),
            ("empty_point", "holed_polygon", "kFalse", "kFalse"),
            ("nan_point", "holed_polygon", "kFalse", "kFalse"),
            ("inside", "empty_polygon", "kFalse", "kFalse"),
            ("null", "holed_polygon", "kNull", "kNull"),
            ("inside", "null", "kNull", "kNull"),
        ]:
            with self.subTest(pair=(point, polygon)):
                self.assertEqual(self.generate.exact("Within", points[point], polygons[polygon]), within)
                self.assertEqual(self.generate.exact("Intersects", points[point], polygons[polygon]), intersects)


if __name__ == "__main__":
    unittest.main()
