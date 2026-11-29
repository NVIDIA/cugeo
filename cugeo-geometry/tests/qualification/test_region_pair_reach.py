# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SpatialBench region-pair reach check (tools/spatialbench_generalization/region_pair_reach.py).

Owns: its reading of the latest canonical attempt and of the stage_program counters, the OPENS rule, its exit
codes, and that its strategy and decline names are the ones backends/cudf/src/stage_executor.cpp writes. Does not own the profile parser (tools/spatialbench_generalization/profile.py) or the runner."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("region_pair_reach",
                                              ROOT / "tools/spatialbench_generalization/region_pair_reach.py")
reach = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reach)


STRATEGIES = dict.fromkeys(("none", "binary_bvh", "packed_str", "quadtree"), 0)
DECLINES = dict.fromkeys(("none", "nonfinite", "capacity", "empty", "degenerate_extent", "construction_failed"), 0)


def operator(cursors: int, **overrides) -> dict:
    """A stage_program record as stage_executor.cpp writes it: every cursor BINARY_BVH with decline NONE."""
    record = {"cugeo_geometry_cudf_query_profile": 1, "stage": "operator", "operator": "stage_program",
              "region_pair_cursors": cursors, "region_pair_cursor_ms": 1.5 * cursors,
              "candidate_pairs": 0, "refinement_pairs": 0, "exact_match_pairs": 0,
              "region_pair_cursor_strategies": STRATEGIES | {"binary_bvh": cursors},
              "region_pair_cursor_declines": DECLINES | {"none": cursors}}
    return record | overrides


class ReachTests(unittest.TestCase):
    def setUp(self) -> None:
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.out / "runs" / "sf1"
        self.runs.mkdir(parents=True)
        for n in range(1, 13):
            self.write(f"q{n}", [operator(1 if n == 9 else 0)])

    def write(self, query: str, records: list[dict], attempt: str = "", rc: int = 0,
              started: str = "2026-11-07T10:00:00") -> None:
        err = self.runs / f"{query}{attempt}.err"
        lines = [json.dumps(r) for r in records]
        lines.append(json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "end_to_end", "elapsed_ms": 10.0}))
        err.write_text("\n".join(lines) + "\n")
        meta = {"case": {"id": query, "family": "canonical"}, "attempt": attempt, "started": started,
                "status": "ok", "engine": {"rc": rc, "err": str(err)},
                "plans": [{"selection": f"stage:READ,{query.upper()},RESULT"}]}
        (self.runs / f"{query}{attempt}.meta.json").write_text(json.dumps(meta))

    def meta(self, query: str, **fields) -> None:
        """Rewrites `query`'s meta with `fields` replaced."""
        path = self.runs / f"{query}.meta.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | fields))

    def check(self) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = reach.main(["--out", str(self.out), "--scale", "sf1"])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_the_expected_reach_passes_and_reports_each_query(self) -> None:
        code, stdout, _ = self.check()
        self.assertEqual(code, 0)
        rows = {line.split("\t")[0]: line.split("\t") for line in stdout.splitlines()[1:]}
        self.assertEqual(sorted(rows, key=lambda q: int(q[1:])), [f"q{n}" for n in range(1, 13)])
        self.assertEqual(rows["q9"][2:], ["1", "binary_bvh=1", "none=1", "1.500",
                                           "stage:READ,Q9,RESULT", "0", "0", "0", "0"])
        self.assertEqual(rows["q8"][2:5], ["0", "-", "-"])

    def test_a_query_that_opens_cursors_reporting_none_fails(self) -> None:
        self.write("q9", [operator(0)])
        code, _, stderr = self.check()
        self.assertEqual(code, 1)
        self.assertIn("q9 opened 0 region-pair cursors, expected at least one", stderr)

    def test_a_query_outside_the_table_that_opens_a_cursor_fails(self) -> None:
        self.write("q8", [operator(2)])
        code, _, stderr = self.check()
        self.assertEqual(code, 1)
        self.assertIn("q8 opened 2 region-pair cursors, expected none", stderr)

    def test_counters_sum_over_records_and_the_latest_attempt_counts(self) -> None:
        self.write("q9", [operator(0)], attempt=".2", started="2026-11-07T11:00:00")
        self.assertEqual(self.check()[0], 1)
        self.write("q9", [operator(1), operator(2)], attempt=".3", started="2026-11-07T12:00:00")
        code, stdout, _ = self.check()
        self.assertEqual(code, 0)
        self.assertIn("q9\tok\t3\tbinary_bvh=3\tnone=3\t4.500", stdout)

    def test_amplification_uses_completed_refinements_and_handles_no_matches(self) -> None:
        self.write("q4", [operator(0, candidate_pairs=20, refinement_pairs=18, exact_match_pairs=3),
                          operator(0, candidate_pairs=10, refinement_pairs=6, exact_match_pairs=1)])
        self.write("q5", [operator(0, candidate_pairs=9, refinement_pairs=7, exact_match_pairs=0)])
        code, stdout, _ = self.check()
        self.assertEqual(code, 0)
        rows = {line.split("\t")[0]: line.split("\t") for line in stdout.splitlines()[1:]}
        self.assertEqual(rows["q4"][-4:], ["30", "24", "4", "6"])
        self.assertEqual(rows["q5"][-4:], ["9", "7", "0", "7"])

    def test_pair_counts_fail_closed(self) -> None:
        for key in reach.PAIR_COUNTS:
            for value in (-1, True, "0", None):
                with self.subTest(key=key, value=value):
                    self.write("q4", [operator(0, **{key: value})])
                    self.assertEqual(self.check()[0], 2)
            record = operator(0)
            del record[key]
            self.write("q4", [record])
            self.assertEqual(self.check()[0], 2)

    def test_unreadable_runs_fail_closed(self) -> None:
        cases = {
            "missing run": lambda: (self.runs / "q4.meta.json").unlink(),
            "failed engine": lambda: self.write("q4", [operator(0)], rc=1),
            "no stage_program record": lambda: self.write("q4", []),
            "missing counter": lambda: self.write("q4", [{k: v for k, v in operator(0).items()
                                                          if k != "region_pair_cursors"}]),
            "negative counter": lambda: self.write("q4", [operator(0, region_pair_cursors=-1)]),
            "boolean counter": lambda: self.write("q4", [operator(0, region_pair_cursors=True)]),
            "string time": lambda: self.write("q4", [operator(0, region_pair_cursor_ms="1")]),
            "malformed strategies": lambda: self.write("q4", [operator(0, region_pair_cursor_strategies=[1])]),
            "empty strategies": lambda: self.write("q4", [operator(0, region_pair_cursor_strategies={})]),
            "empty declines": lambda: self.write("q4", [operator(0, region_pair_cursor_declines={})]),
            "unknown strategy": lambda: self.write("q4", [operator(0, region_pair_cursor_strategies=STRATEGIES | {
                "bogus": 7})]),
            "unknown decline": lambda: self.write("q4", [operator(0, region_pair_cursor_declines=DECLINES | {
                "bogus": 7})]),
            "strategies off the cursor count": lambda: self.write("q4", [operator(0, region_pair_cursor_strategies=(
                STRATEGIES | {"binary_bvh": 1}))]),
            "declines off the cursor count": lambda: self.write("q4", [operator(0, region_pair_cursor_declines=(
                DECLINES | {"capacity": 2}))]),
            "infinite time": lambda: self.write("q4", [operator(0, region_pair_cursor_ms=float("inf"))]),
            "nan time": lambda: self.write("q4", [operator(0, region_pair_cursor_ms=float("nan"))]),
            "negative time": lambda: self.write("q4", [operator(0, region_pair_cursor_ms=-1.0)]),
            "missing stderr": lambda: (self.runs / "q4.err").unlink(),
            "malformed meta": lambda: (self.runs / "q4.meta.json").write_text("{"),
            "meta without engine": lambda: (self.runs / "q4.meta.json").write_text(json.dumps(
                {"case": {"id": "q4", "family": "canonical"}, "attempt": "", "started": "2026-11-07T10:00:00"})),
            "list meta": lambda: (self.runs / "q4.meta.json").write_text("[]"),
            "string case": lambda: self.meta("q4", case="q4"),
            "null case": lambda: self.meta("q4", case=None),
            "null engine": lambda: self.meta("q4", engine=None),
            "integer engine err": lambda: self.meta("q4", engine={"rc": 0, "err": 5}),
            "string plans": lambda: self.meta("q4", plans="stage:READ"),
            "null plans entry": lambda: self.meta("q4", plans=[None]),
            "string plans entry": lambda: self.meta("q4", plans=["stage:READ"]),
            "integer status": lambda: self.meta("q4", status=1),
            "401-digit time": lambda: self.write("q4", [operator(0, region_pair_cursor_ms=10 ** 400)]),
        }
        for name, breaks in cases.items():
            with self.subTest(name):
                self.setUp()
                breaks()
                code, _, stderr = self.check()
                self.assertEqual(code, 2)
                self.assertIn("q4", stderr)

    def test_a_query_reads_only_its_own_files_and_names_the_unreadable_one(self) -> None:
        (self.runs / "q10.meta.json").write_text("{")
        code, _, stderr = self.check()
        self.assertEqual(code, 2)
        self.assertIn("q10: ", stderr)
        self.assertIn("q10.meta.json", stderr)
        self.assertNotIn("q1: ", stderr)
        self.write("q1", [operator(0)], attempt=".2", started="2026-11-07T11:00:00")
        (self.runs / "q10.meta.json").unlink()
        self.write("q10", [operator(0)])
        self.assertEqual(self.check()[0], 0)

    def test_the_name_tables_are_the_ones_the_profile_writes(self) -> None:
        source = (ROOT / "backends/cudf/src/stage_plan/stage_values.hpp").read_text()
        struct = re.search(r"\bstruct RegionPairCursors final \{", source)
        self.assertIsNotNone(struct, "stage_values.hpp declares no RegionPairCursors")
        source = source[struct.start():]
        for array, tool, fixture in (("kStrategyNames", reach.STRATEGIES, STRATEGIES),
                                     ("kDeclineNames", reach.DECLINES, DECLINES)):
            with self.subTest(array):
                found = re.search(r"\s" + array + r"\{([^}]*)\}", source)
                self.assertIsNotNone(found, f"stage_values.hpp declares no {array}")
                names = re.findall(r'"([a-z_]+)"', found.group(1))
                self.assertTrue(names)
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual(set(names), tool)
                self.assertEqual(set(names), set(fixture))

    def test_an_undecodable_file_is_unreadable_and_named(self) -> None:
        nested = "[" * 10_000 + "]" * 10_000
        cases = {
            "nested-array meta": (lambda: (self.runs / "q4.meta.json").write_text(nested), ["q4.meta.json"]),
            "nested-object meta": (lambda: (self.runs / "q4.meta.json").write_text(
                '{"a":' * 10_000 + "1" + "}" * 10_000), ["q4.meta.json"]),
            "null byte in err path": (lambda: self.meta("q4", engine={"rc": 0, "err": "q4\x00.err"}),
                                      ["q4.meta.json", "'q4\\x00.err'"]),
            "nested profile line": (lambda: (self.runs / "q4.err").write_text(
                '{"cugeo_geometry_cudf_query_profile": 1, "x": ' + nested + "}\n"), ["q4.meta.json", "q4.err"]),
        }
        for name, (breaks, named) in cases.items():
            with self.subTest(name):
                self.setUp()
                breaks()
                code, _, stderr = self.check()
                self.assertEqual(code, 2)
                self.assertIn("q4: ", stderr)
                for text in named:
                    self.assertIn(text, stderr)


if __name__ == "__main__":
    unittest.main()
