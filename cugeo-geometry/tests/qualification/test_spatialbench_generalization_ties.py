# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SpatialBench generalization runner's LIMIT tie rule (`ties = "final-row"`).

Owns: run.py's ORDER BY key mapping (order_by_keys, with_limit) and BoundaryTie through compare(), grade(),
the reference cache and the generic route. Does not own the rest of the grading
(test_spatialbench_generalization_run.py)."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spatialbench_generalization_run import patch_reference_roots  # noqa: E402

SPEC = importlib.util.spec_from_file_location("sbg_run_ties", ROOT / "tools/spatialbench_generalization/run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)

COLUMNS = ["t_tripkey", "d", "name"]
BY_METRIC = "SELECT t.t_tripkey, ST_Distance(a, b) AS d, t.name FROM trip t ORDER BY d DESC LIMIT 3"
BY_METRIC_THEN_KEY = ("SELECT t.t_tripkey, ST_Distance(a, b) AS d, t.name FROM trip t "
                      "ORDER BY d DESC, t.t_tripkey ASC LIMIT 3")


def case(sql: str, **overrides) -> dict:
    base = {"ordered": True, "exact": False, "rtol": run.RTOL, "atol": run.ATOL, "columns": None,
            "ties": "final-row", "tie_columns": None, "tie_atol": 0.0, "sql": sql}
    return base | overrides


def reference(rows: list[tuple]) -> dict:
    return {"status": "ok", "columns": COLUMNS,
            "rows": [[["int", k], ["float", d], ["string", n]] for k, d, n in rows]}


class Extender:
    """extend(n) over a full ordered reference answer; records the LIMITs asked for."""

    def __init__(self, rows: list[tuple] | None) -> None:
        self.rows, self.calls = rows, []

    def __call__(self, n: int) -> dict | None:
        self.calls.append(n)
        return None if self.rows is None else reference(self.rows[:n])


class BoundaryTieTests(unittest.TestCase):
    # Ordered by d DESC only: rows 3 and 4 tie at the cap of 3, row 5 does not.
    FULL = [(1, 9.0, "a"), (2, 8.0, "b"), (3, 7.0, "c"), (4, 7.0, "d"), (5, 6.0, "e")]

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def tsv(self, rows: list[tuple]) -> str:
        path = Path(self.dir.name) / "ours.tsv"
        path.write_text("t_tripkey\td\tname\n" + "".join(f"{k}\t{d!r}\t{n}\n" for k, d, n in rows))
        return str(path)

    def grade(self, ours: list[tuple], full: list[tuple] | None = None, sql: str = BY_METRIC, cap: int = 3,
              extend: Extender | None = None, **overrides) -> tuple[bool, str]:
        full = self.FULL if full is None else full
        self.extend = Extender(full) if extend is None else extend
        return run.compare(reference(full[:cap]), self.tsv(ours), case(sql, **overrides), cap, self.extend)

    def test_identical_results_need_no_proof(self) -> None:
        ok, detail = self.grade(self.FULL[:3])
        self.assertTrue(ok, detail)
        self.assertEqual(self.extend.calls, [])

    def test_a_different_tied_row_is_proven_and_tolerated(self) -> None:
        ok, detail = self.grade(self.FULL[:2] + [self.FULL[3]])
        self.assertTrue(ok, detail)
        self.assertIn("LIMIT tie tolerated: our rows [2] tie the reference's last row on d", detail)
        self.assertIn("tied rows [3] under LIMIT 106", detail)
        self.assertIn("row 2 col 0 t_tripkey(int): ref=3 ours='4'", detail)

    def test_a_wrong_metric_on_the_last_row_is_wrong(self) -> None:
        for metric in (7.5, 6.0):  # 7.5 does not tie; 6.0 ties nothing at the cap either
            ok, detail = self.grade(self.FULL[:2] + [(3, metric, "c")])
            self.assertFalse(ok, detail)
            self.assertIn("does not tie the reference's last row on d", detail)

    def test_a_wrong_identity_with_a_tied_metric_is_wrong(self) -> None:
        # The key ties, but no tied reference row is (3, 7.0, "zzz"): a wrong non-key cell.
        ok, detail = self.grade(self.FULL[:2] + [(3, 7.0, "zzz")])
        self.assertFalse(ok, detail)
        self.assertIn("our row 2 is not one of the 2 reference rows tied with its last row on d under LIMIT 106",
                      detail)

    def test_a_garbage_row_is_wrong(self) -> None:
        for garbage in ((77, 1.25, "q"), (99, 7.0, "d")):  # untied; tied key but not a reference row
            ok, detail = self.grade(self.FULL[:2] + [garbage])
            self.assertFalse(ok, detail)
            self.assertIn("no LIMIT tie", detail)

    def test_a_different_row_that_does_not_tie_is_wrong(self) -> None:
        ok, detail = self.grade(self.FULL[:2] + [self.FULL[4]])  # the next reference row, but not tied
        self.assertFalse(ok, detail)
        self.assertIn("does not tie the reference's last row", detail)

    def test_a_short_result_is_wrong(self) -> None:
        full = [(k, 100.0 - k, "x") for k in range(1, 102)]
        ok, detail = self.grade(full[:99], full, cap=100)
        self.assertFalse(ok, detail)
        self.assertIn("row count ours 99 vs ref 100", detail)

    def test_no_tie_below_the_cap(self) -> None:
        # The reference has 2 rows under LIMIT 3: nothing was cut off, so the last row has no alternative.
        ok, detail = self.grade([self.FULL[0], self.FULL[3]], self.FULL[:2])
        self.assertFalse(ok, detail)
        self.assertEqual(self.extend.calls, [])

    def test_a_difference_before_the_tie_group_is_wrong(self) -> None:
        ok, detail = self.grade([self.FULL[0], (6, 8.0, "z"), self.FULL[3]])
        self.assertFalse(ok, detail)
        self.assertIn("row 1 differs before the reference's tie group at the cap", detail)

    def test_a_reordered_tie_group_spanning_rows_is_tolerated(self) -> None:
        full = [(1, 9.0, "a"), (2, 7.0, "b"), (3, 7.0, "c"), (4, 7.0, "d")]
        ok, detail = self.grade([full[0], full[3], full[1]], full)
        self.assertTrue(ok, detail)
        self.assertIn("our rows [1, 2]", detail)

    def test_a_duplicated_tied_row_is_wrong(self) -> None:
        full = [(1, 9.0, "a"), (2, 7.0, "b"), (3, 7.0, "c"), (4, 7.0, "d")]
        ok, detail = self.grade([full[0], full[1], full[1]], full)
        self.assertFalse(ok, detail)

    def test_the_proof_widens_until_the_tie_group_ends(self) -> None:
        full = [(1, 9.0, "a")] + [(k, 7.0, "t") for k in range(2, 400)] + [(400, 1.0, "z")]
        ok, detail = self.grade([full[0], full[300]], full, cap=2)
        self.assertTrue(ok, detail)
        self.assertEqual(self.extend.calls, [104, 1040])
        ok, detail = self.grade([full[0], (999, 7.0, "t")], full, cap=2)
        self.assertFalse(ok, detail)
        self.assertEqual(self.extend.calls, [104, 1040])  # 1040 returned the whole group: no further widening

    def test_float_keys_within_tolerance_tie_before_later_keys(self) -> None:
        # Ordered by d then key; ours computed row 4's d a few ulps above row 3's, so it picked row 4.
        full = [(1, 9.0, "a"), (2, 8.0, "b"), (3, 7.000000000004, "c"), (4, 7.0, "d"), (5, 6.0, "e")]
        ok, detail = self.grade(full[:2] + [(4, 7.000000000005, "d")], full, BY_METRIC_THEN_KEY)
        self.assertTrue(ok, detail)
        # Exactly equal floats fall through to the unique key, which decides: no tie.
        full = [(1, 9.0, "a"), (2, 8.0, "b"), (3, 7.0, "c"), (4, 7.0, "d")]
        ok, detail = self.grade(full[:2] + [full[3]], full, BY_METRIC_THEN_KEY)
        self.assertFalse(ok, detail)
        self.assertIn("does not tie the reference's last row on d, t_tripkey", detail)

    def test_without_a_larger_reference_a_tie_is_unproven_and_wrong(self) -> None:
        # A real different tied row, and an invented row that only ties on the key: neither can be proven.
        for ours in (self.FULL[:2] + [self.FULL[3]], self.FULL[:2] + [(99, 7.0, "garbage")]):
            for extend in (Extender(None), None):
                ok, detail = run.compare(reference(self.FULL[:3]), self.tsv(ours), case(BY_METRIC), 3, extend)
                self.assertFalse(ok, detail)
                self.assertIn("unproven", detail)

    def test_a_row_duplicated_from_before_the_tie_group_is_wrong(self) -> None:
        # Float keys within tolerance tie non-transitively: row 1 ties the last row (d within 1e-12) although
        # row 2 (equal d, smaller name) does not, so row 1 precedes the tie group at the cap. Repeating row 1
        # in place of the last row must not borrow row 1's reference row for the proof.
        sql = "SELECT t.t_tripkey, d, name FROM t ORDER BY d, name LIMIT 4"
        full = [(1, 0.5, "a"), (2, 1.0 - 1e-12, "z"), (3, 1.0, "a"), (4, 1.0, "m"), (5, 2.0, "q")]
        ok, detail = self.grade(full[:3] + [full[1]], full, sql, cap=4)
        self.assertFalse(ok, detail)
        self.assertIn("our row 3 is not one of the 2 reference rows tied with its last row", detail)

    def test_a_proof_that_cannot_widen_does_not_fall_back(self) -> None:
        # LIMIT 104 lacks our row and the group runs past it; LIMIT 1040 is unavailable (timeout, OOM).
        full = [(1, 9.0, "a")] + [(k, 7.0, f"t{k}") for k in range(2, 400)]

        class FirstOnly(Extender):
            def __call__(self, n: int) -> dict | None:
                return super().__call__(n) if not self.calls else self.calls.append(n)
        ok, detail = self.grade([full[0], (999, 7.0, "garbage")], full, cap=2, extend=FirstOnly(full))
        self.assertFalse(ok, detail)
        self.assertEqual(self.extend.calls, [104, 1040])
        self.assertIn("under LIMIT 104, and the reference under LIMIT 1040 is unavailable", detail)

    def test_a_larger_reference_that_does_not_fit_is_wrong(self) -> None:
        class Narrow(Extender):
            def __call__(self, n: int) -> dict | None:
                self.calls.append(n)
                return {"status": "ok", "columns": ["t_tripkey"], "rows": [[["int", k]] for k, _, _ in self.rows[:n]]}
        ok, detail = self.grade(self.FULL[:2] + [self.FULL[3]], extend=Narrow(self.FULL))
        self.assertFalse(ok, detail)
        self.assertIn("the reference under LIMIT 106 does not fit", detail)

    def test_invented_and_duplicated_tied_rows_are_wrong_with_a_larger_reference(self) -> None:
        sql = "SELECT t.t_tripkey, d, name FROM t ORDER BY d DESC LIMIT 4"
        full = [(1, 9.0, "a"), (2, 7.0, "b"), (3, 7.0, "c"), (4, 7.0, "d"), (5, 7.0, "e"), (6, 1.0, "f")]
        for ours in ([full[0], (77, 7.0, "x"), (88, 7.0, "y"), (99, 7.0, "z")],  # invented identities
                     [full[0], full[1], full[1], full[1]],  # a duplicated tied row
                     [full[0], full[1], full[2], full[1]]):  # a second copy of an earlier row
            ok, detail = self.grade(ours, full, sql, cap=4)
            self.assertFalse(ok, detail)
            self.assertIn("is not one of the", detail)

    def test_a_reordering_within_the_cap_is_proven_by_the_larger_reference(self) -> None:
        sql = "SELECT t.t_tripkey, d, name FROM t ORDER BY d DESC LIMIT 4"
        full = [(1, 9.0, "a"), (2, 7.0, "b"), (3, 7.0, "c"), (4, 7.0, "d")]
        reordered = [full[0], full[3], full[1], full[2]]
        ok, detail = self.grade(reordered, full, sql, cap=4)
        self.assertTrue(ok, detail)
        self.assertIn("under LIMIT 108", detail)
        self.assertEqual(self.extend.calls, [108])
        ok, detail = self.grade(reordered, full, sql, cap=4, extend=Extender(None))
        self.assertFalse(ok, detail)
        self.assertIn("unproven", detail)

    def test_a_reordering_outside_the_tie_group_is_wrong(self) -> None:
        ok, detail = self.grade([self.FULL[1], self.FULL[0], self.FULL[2]])
        self.assertFalse(ok, detail)
        self.assertIn("differs before the reference's tie group", detail)

    def test_null_keys_tie_only_with_null(self) -> None:
        sql = "SELECT t.t_tripkey, d, name FROM t ORDER BY d DESC NULLS FIRST LIMIT 2"
        full = [(1, None, "a"), (2, None, "b"), (3, None, "c"), (4, 5.0, "d")]

        def ref(rows):
            return {"status": "ok", "columns": COLUMNS, "rows": [[["int", k], None if d is None else ["float", d],
                                                                 ["string", n]] for k, d, n in rows]}

        def tsv(rows):
            path = Path(self.dir.name) / "ours.tsv"
            null = "\\N"
            path.write_text("t_tripkey\td\tname\n" + "".join(
                f"{k}\t{null if d is None else repr(d)}\t{n}\n" for k, d, n in rows))
            return str(path)

        def check(sql, full, cap, ours, want):
            ok, detail = run.compare(ref(full[:cap]), tsv(ours), case(sql), cap, lambda n: ref(full[:n]))
            self.assertEqual(ok, want, detail)
        for ours, want in (([full[0], full[2]], True), ([full[0], full[3]], False), ([full[0], full[0]], False)):
            check(sql, full, 2, ours, want)
        # NULLS LAST: the NULL tie group at the cap does not absorb the non-NULL row before it.
        full = [(1, 9.0, "a"), (2, 8.0, "b"), (3, None, "c"), (4, None, "d")]
        sql = "SELECT t.t_tripkey, d, name FROM t ORDER BY d DESC NULLS LAST LIMIT 3"
        check(sql, full, 3, [full[0], full[1], full[3]], True)
        check(sql, full, 3, [full[0], full[2], full[1]], False)

    def test_a_long_tie_group_of_equal_rows_does_not_exhaust_the_stack(self) -> None:
        # Every augmenting path runs through the whole group of equal rows; a recursive matcher overflows.
        cap = 300
        full = [(1, 9.0, "a")] + [(7, 7.0, "same")] * (cap + 50) + [(8, 7.0, "other")]
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(150)
        try:
            ok, detail = self.grade(full[:cap - 1] + [full[-1]], full, BY_METRIC.replace("LIMIT 3", f"LIMIT {cap}"),
                                    cap=cap)
        finally:
            sys.setrecursionlimit(limit)
        self.assertTrue(ok, detail)

    def test_keys_outside_the_result_never_tie(self) -> None:
        sql = "SELECT t.t_tripkey, d, name FROM trip t ORDER BY t.t_fare DESC LIMIT 3"
        ok, detail = self.grade(self.FULL[:2] + [self.FULL[3]], sql=sql)
        self.assertFalse(ok, detail)
        self.assertIn("ORDER BY keys are not all output columns", detail)

    def test_ties_none_tolerates_nothing(self) -> None:
        ok, _ = self.grade(self.FULL[:2] + [self.FULL[3]], ties="none")
        self.assertFalse(ok)


class OrderByKeyTests(unittest.TestCase):
    def test_keys_map_to_output_positions(self) -> None:
        cases = {
            "SELECT t.t_tripkey, x AS d FROM t ORDER BY d DESC NULLS LAST, t.t_tripkey ASC LIMIT 5": [1, 0],
            "SELECT t.t_tripkey, ST_Distance(a, b) AS d FROM t ORDER BY ST_Distance(a,  b) ASC LIMIT 5": [1],
            "SELECT a.k, b.k AS other FROM a, b ORDER BY b.k, a.k LIMIT 2": [1, 0],
            "SELECT k, v FROM t ORDER BY 2 DESC, 1 LIMIT 3;": [1, 0],
            "SELECT k, v FROM t ORDER BY 3 LIMIT 3": [None],
            "SELECT * FROM t ORDER BY 2 LIMIT 3": [1],
            "SELECT * FROM t ORDER BY v LIMIT 3": [None],
            "SELECT k, COUNT(*) n FROM t GROUP BY k ORDER BY n DESC, k LIMIT 3": [1, 0],
            ("WITH c AS (SELECT k, v FROM t ORDER BY v LIMIT 9) SELECT v AS w, k FROM c "
             "WHERE k IN (SELECT k FROM u ORDER BY k LIMIT 3) ORDER BY w, k LIMIT 4"): [0, 1],
            "SELECT k, 'a, b' AS s FROM t ORDER BY s LIMIT 1": [1],
            "-- top\nSELECT k AS id, v FROM t ORDER BY id ASC\nLIMIT 7\n": [0],
            "SELECT k, CASE WHEN a = 0 THEN 0.0 ELSE b END AS iou FROM t ORDER BY iou DESC, k LIMIT 9": [1, 0],
            # Without AS, only a column reference or a parenthesized expression takes an alias.
            "SELECT a.k, x IS NULL, CASE WHEN b THEN 1 ELSE 0 END FROM t a ORDER BY k LIMIT 3": [0],
            "SELECT k, v + w total FROM t ORDER BY total LIMIT 3": [None],
            "SELECT k, (v + w) total FROM t ORDER BY total LIMIT 3": [1],
            "SELECT k AS z, z AS k FROM t ORDER BY k LIMIT 3": [1],  # an output name wins over an input column
            # A set operation's columns are named by its first branch; its ORDER BY takes names or ordinals only.
            "SELECT a AS y, b AS x FROM t UNION ALL SELECT a AS x, b AS y FROM u ORDER BY x LIMIT 5": [1],
            "SELECT a, b FROM t UNION SELECT c, d FROM u ORDER BY 2, a LIMIT 5": [1, 0],
            "SELECT t.a FROM t EXCEPT SELECT u.a FROM u ORDER BY t.a LIMIT 5": [None],
        }
        for sql, keys in cases.items():
            self.assertEqual(run.order_by_keys(sql), keys, sql)

    def test_no_capped_order_by(self) -> None:
        self.assertIsNone(run.order_by_keys("SELECT k FROM t ORDER BY k"))
        self.assertIsNone(run.order_by_keys("SELECT k FROM t LIMIT 3"))
        self.assertIsNone(run.order_by_keys("SELECT k FROM (SELECT k FROM t ORDER BY k LIMIT 3) s"))

    def test_with_limit_replaces_the_trailing_limit(self) -> None:
        self.assertEqual(run.with_limit("SELECT k FROM t ORDER BY k\nLIMIT 10;\n", 106),
                         "SELECT k FROM t ORDER BY k\nLIMIT 106\n")
        self.assertIsNone(run.with_limit("SELECT k FROM t ORDER BY k", 106))


class ProofSourceTests(unittest.TestCase):
    """Where the larger-LIMIT answer comes from: the reference, for the default and the generic route."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.out = Path(self.dir.name)
        patch_reference_roots(self, run)

    def test_the_reference_extender_runs_and_caches_the_wider_query(self) -> None:
        c = {"id": "c", "class": "novel", "expect": "", "ref_engine": "sedonadb", "tables": {},
             "ref_sql": "SELECT k FROM t ORDER BY k\nLIMIT 3\n"}
        rdir = self.out / "refs" / "sf1"
        rdir.mkdir(parents=True)
        identity = run.reference_identity(c, "sf1", "SELECT k FROM t ORDER BY k\nLIMIT 10\n", ["sedonadb"])
        (rdir / "c.limit10.json").write_text(json.dumps({"reference": identity, "engine": "sedonadb", "columns": ["k"],
                                                         "rows": [[["int", 1]]]}))
        extend = run.reference_extender(c, "sf1", self.out / "refs", 0, False)
        self.assertEqual(extend(10)["rows"], [[["int", 1]]])
        self.assertIsNone(extend(20))  # not cached and not allowed to run
        self.assertFalse((rdir / "c.json").exists())
        self.assertIsNone(run.reference_extender(c | {"ref_sql": "SELECT k FROM t"}, "sf1", self.out / "refs", 0, True)(10))

    def test_the_generic_route_proves_its_tie_with_the_reference(self) -> None:
        c = case("SELECT k, d FROM t ORDER BY d DESC LIMIT 2") | {
            "id": "c", "pg_types": None, "skip": {}, "admission": "admit", "generic_tier": "merge",
            "generic_timeout": None, "ref_engine": "duckdb", "parent": "none", "class": "novel", "expect": "reference", "tables": {},
            "ref_sql": "SELECT k, d FROM t ORDER BY d DESC LIMIT 2\n"}
        rdir = self.out / "runs" / "sf1"
        rdir.mkdir(parents=True)
        (rdir / "c.meta.json").write_text(json.dumps(
            {"case": {"id": "c"}, "started": "2026-10-09T00:00:00", "attempt": "", "status": "ok",
             "engine": {"rc": 0}, "plans": [{"selection": "stage:fused", "fused": ["SCALAR_REGION_POINT_COUNT"], "demand": []}],
             "strategies": []}))

        def engine(case_, scale, out, timeout, sx, env, attempt, sx_args=(), guard=None):
            base = out / "runs" / scale / "c"
            base.parent.mkdir(parents=True, exist_ok=True)
            Path(f"{base}.tsv").write_text("k\td\n1\t9\n3\t7\n")
            Path(f"{base}.err").write_text('{"cugeo_geometry_cudf_query_profile":1,"stage":"select","fused":[]}\n'
                                           '{"cugeo_geometry_cudf_query_profile":1,"stage":"strategies",'
                                           '"stages":[{"stage":0,"strategy":"DEFAULT"}]}\n')
            return {"rc": 0, "oom": None, "failure": None, "error": "", "e2e_ms": 1.0, "wall_ms": 1.0, "cmd": [],
                    "tsv": f"{base}.tsv", "err": f"{base}.err"}

        def reference_(case_, scale, refs, timeout, allow_run, sql=None, stem=None):
            rows = [(1, 9), (2, 7)] if stem is None else [(1, 9), (2, 7), (3, 7), (4, 5)]
            self.stems.append(stem)
            return {"status": "ok", "columns": ["k", "d"], "rows": [[["int", k], ["int", d]] for k, d in rows]}
        self.stems: list[str | None] = []
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=None, scale=["sf1"],
                                  rerun=False, include_skipped=False, no_ref=False, ref_timeout=1, timeout=60,
                                  sx_arg=[], route="generic", tier="merge")
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent"}), \
                mock.patch.object(run, "load_cases", return_value=[c]), \
                mock.patch.object(run, "run_engine", side_effect=engine) as calls, \
                mock.patch.object(run, "reference", side_effect=reference_), \
                contextlib.redirect_stdout(io.StringIO()):
            run.cmd_run(args)
        meta = json.loads((self.out / "generic" / "runs" / "sf1" / "c.meta.json").read_text())
        self.assertEqual(meta["status"], "ok", meta["detail"])
        self.assertIn("LIMIT tie tolerated", meta["detail"])
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(self.stems, [None, "c.limit104"])


if __name__ == "__main__":
    unittest.main()
