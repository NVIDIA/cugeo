# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The results history keeps each run's summary, JUnit, test-record and SpatialBench rows once, refuses what it
does not recognise, and answers its three questions from the rows it kept."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import results_history  # noqa: E402
import results_history_query  # noqa: E402

RESULT_COLUMNS = results_history.RESULT_COLUMNS

SHA_A, SHA_B, SHA_C = "a" * 40, "b" * 40, "c" * 40
CTEST_JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="4">
  <testcase name="passes" classname="passes" time="1.5" status="run">
    <properties><property name="cmake_labels" value="tier:merge;sanitizer"/></properties>
  </testcase>
  <testcase name="fails" classname="fails" time="2.25" status="fail">
    <properties><property name="cmake_labels" value="tier:merge"/></properties>
    <failure message="Failed"/>
  </testcase>
  <testcase name="skips" classname="skips" time="0" status="notrun">
    <properties><property name="cmake_labels" value="tier:nightly"/></properties>
    <skipped message="SKIP_RETURN_CODE=77"/>
  </testcase>
  <testcase name="off" classname="off" time="0" status="disabled"/>
</testsuite>
"""
EMPTY_CTEST_JUNIT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)"
	tests="0"
	failures="0"
	disabled="0"
	skipped="0"
	hostname=""
	time="0"
	timestamp="2026-10-16T10:08:08"/>
"""
GATE_START = datetime(2026, 2, 3, 10, 0, tzinfo=timezone.utc)


def results_tsv(rows: list[dict]) -> str:
    lines = ["\t".join(RESULT_COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(row.get(column, "")) for column in RESULT_COLUMNS))
    return "\n".join(lines) + "\n"


def case_row(case_id: str, scale: str, e2e: str, outcome: str = "ok-fast", runs: int = 1) -> dict:
    return {"case_id": case_id, "family": "canonical", "parent": case_id.upper(), "class": "canonical",
            "scale": scale, "outcome": outcome, "e2e_ms": e2e, "wall_ms": "900", "runs": runs, "rows": 10,
            "ref_rows": 10, "ref_engine": "sedonadb", "ref_ms": "55.5"}


def profile(peak: int, free: int, limit: int = 0) -> str:
    return "\n".join([
        json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "bootstrap", "device_free_bytes": free,
                    "device_memory_limit_bytes": limit}),
        "a log line that is not a profile event",
        json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "device_memory", "peak_bytes": peak // 2}),
        json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "device_memory", "peak_bytes": peak}),
        json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "end_to_end", "elapsed_ms": 1.0}),
    ]) + "\n"


def attempt(runs: Path, case_id: str, suffix: str, started: str, peak: int, free: int, limit: int = 0) -> None:
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{case_id}{suffix}.meta.json").write_text(json.dumps(
        {"case": {"id": case_id}, "attempt": suffix, "started": started}))
    (runs / f"{case_id}{suffix}.err").write_text(profile(peak, free, limit))


def touch(path: Path, when: datetime) -> None:
    os.utime(path, (when.timestamp(), when.timestamp()))


class HistoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.planning = self.work / "planning"
        self.root = self.work / "history"

    def train(self, train: str, run_name: str, summary: list[str], sha: str = SHA_C, *,
              cases: dict[str, str] | None = None, started: datetime = GATE_START) -> Path:
        """A gate run as run-gate.sh leaves it, started at `started` and ended 2.5 hours later; `cases` maps each
        tier-2 case to its e2e_ms, with one attempt's profile."""
        run = self.planning / "trains" / train / run_name
        run.mkdir(parents=True)
        (run.parent / f"{run_name}.summary").write_text("\n".join(summary) + "\n")
        (run.parent / f"{run_name}.sha").write_text(sha + "\n")
        touch(run.parent / f"{run_name}.sha", started)
        touch(run.parent / f"{run_name}.summary", started + timedelta(hours=2, minutes=30))
        if cases is not None:
            bench = run / "tier2"
            bench.mkdir()
            (bench / "results.tsv").write_text(results_tsv([case_row(case, "sf1", e2e) for case, e2e in cases.items()]))
            for case in cases:
                attempt(bench / "runs/sf1", case, "", "2026-02-03T10:30:00", 4096, 1 << 30)
        return run

    def history(self, *args: str) -> tuple[int, str, str]:
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = results_history.main(["--root", str(self.root), *args])
        return status, out.getvalue(), err.getvalue()

    def ingest(self, run: Path, host: str = "workstation") -> tuple[int, str, str]:
        return self.history("--host", host, "ingest", str(run))

    def query(self, *args: str) -> tuple[int, list[dict[str, str]]]:
        with redirect_stdout(io.StringIO()) as out:
            status = results_history_query.main(["--root", str(self.root), *args])
        header, *rows = out.getvalue().splitlines()
        return status, [dict(zip(header.split("\t"), row.split("\t"))) for row in rows]

    def rows(self, kind: str) -> list[dict]:
        table = pq.read_table(self.root / f"kind={kind}", partitioning="hive")
        return sorted(table.to_pylist(), key=lambda row: json.dumps(row, default=str, sort_keys=True))

    def parquet_files(self) -> list[Path]:
        return sorted(self.root.rglob("*.parquet")) if self.root.exists() else []


class SourceTests(HistoryTest):
    def test_a_gate_run_keeps_its_summary_junit_and_spatialbench_rows(self) -> None:
        run = self.train("train-3", "run1", [
            "FAIL ctest-cugeo-geometry-cuda rc=8 log=/logs/ctest-cugeo-geometry-cuda.log",
            "FAIL python-api rc=1 log=/logs/python-api.log", "PASS tier2 (365 s)"], sha=SHA_A, cases={"q1": "120.5"})
        (run / "ctest-cugeo-geometry-cuda.junit.xml").write_text(CTEST_JUNIT)
        runs = run / "tier2/runs/sf1"
        attempt(runs, "q1", ".2", "2026-02-03T11:30:00", 8192, 2 << 30, 4 << 30)
        attempt(runs, "q10", "", "2026-02-03T11:40:00", 1, 1)
        status, out, _ = self.ingest(run, "host-a")
        self.assertEqual(status, 0, out)
        self.assertEqual(out, f"INGESTED {run} spatialbench=1 test=4 gate=3\n")

        shared = {"run_id": "train-3/run1", "origin": "train", "area": "train-3", "commit": SHA_A,
                  "gpu_name": None, "compute_capability": None, "driver": None, "cuda": None, "tier": None,
                  "started_at": GATE_START, "ended_at": GATE_START + timedelta(hours=2, minutes=30), "host": "host-a"}
        gate = self.rows("gate")
        for row in gate:
            self.assertEqual({key: row[key] for key in shared}, shared)
        self.assertEqual(sorted((row["suite"], row["status"], row["duration_s"], row["failure_class"]) for row in gate),
                         [("ctest-cugeo-geometry-cuda", "FAIL", None, "exit-8"), ("python-api", "FAIL", None, "exit-1"),
                          ("tier2", "PASS", 365.0, None)])
        tests = {(row["suite"], row["test"]): row for row in self.rows("test")}
        self.assertEqual({key: (row["framework"], row["status"], row["time_s"], row["labels"], row["test_tier"])
                          for key, row in tests.items()}, {
            ("ctest-cugeo-geometry-cuda", "passes"): ("ctest", "pass", 1.5, ["tier:merge", "sanitizer"], "merge"),
            ("ctest-cugeo-geometry-cuda", "fails"): ("ctest", "fail", 2.25, ["tier:merge"], "merge"),
            ("ctest-cugeo-geometry-cuda", "skips"): ("ctest", "skip", 0.0, ["tier:nightly"], "nightly"),
            ("ctest-cugeo-geometry-cuda", "off"): ("ctest", "disabled", 0.0, [], None)})
        self.assertEqual(tests[("ctest-cugeo-geometry-cuda", "skips")]["detail"], "SKIP_RETURN_CODE=77")
        [bench] = self.rows("spatialbench")
        self.assertEqual({key: bench[key] for key in ("suite", "case_id", "scale", "outcome", "e2e_ms", "wall_ms",
                                                      "parent_e2e_ms", "runs", "rows", "ref_ms", "layer")},
                         {"suite": "tier2", "case_id": "q1", "scale": "sf1", "outcome": "ok-fast",
                          "e2e_ms": 120.5, "wall_ms": 900.0, "parent_e2e_ms": None, "runs": 1, "rows": 10,
                          "ref_ms": 55.5, "layer": None})
        self.assertEqual((bench["peak_device_bytes"], bench["device_free_bytes"], bench["device_memory_limit_bytes"]),
                         (8192, 2 << 30, 4 << 30), "the profile is the latest attempt's, whose outcome the row reports")
        self.assertEqual([path.relative_to(self.root).parts[:3] for path in self.parquet_files()],
                         [(f"kind={kind}", "host=host-a", "date=2026-02-03") for kind in ("gate", "spatialbench",
                                                                                         "test")])

    def test_a_gate_run_keeps_its_timeline_retries_and_test_records(self) -> None:
        run = self.train("train-3", "run1", [
            f"tier merge; ctest labels ^tier:(merge)$; logs {self.planning}/trains/train-3/run1",
            "PASS cargo-fmt (2 s)",
            "gpu_run: device 0: waiting 0 s for 4 of 4 slots",
            "FAIL ctest-cugeo-geometry-cuda rc=8 log=/logs/ctest-cugeo-geometry-cuda.log",
            "TIMEOUT ctest-cugeo-geometry-cuda (retried once): slow_a slow_b log=/logs/ctest-cugeo-geometry-cuda.log",
            "SKIP descriptor-ctest: no reference container log=/logs/x.log",
            "FAIL tier2: no result (its lane ended before it recorded one)",
            "FAIL gate: required suite descriptor-ctest skipped",
            "logs: /logs", "gate: pass=1 skip=1 fail=2 lanes=ok", "all-suites=1"])
        (run / "timeline.tsv").write_text("suite\tlane\tstart_s\tend_s\tresult\ncargo-fmt\tcpu\t3\t5\tPASS\n"
                                          "ctest-cugeo-geometry-cuda\tgpu1\t3\t1941\tFAIL\n"
                                          "descriptor-ctest\tcpu\t5\t6\tSKIP\n")
        (run / "python-api.tests.tsv").write_text(
            "# root: /checkout\ntest\ttier\toutcome\tdetail\tfile\tseconds\texempt\n"
            "tests.test_cugeo.A.test_ok\tmerge\tpass\t-\ttests/test_cugeo.py\t1.250\t-\n"
            "tests.test_cugeo.A.test_slow\tnightly\tskip\tnightly tier\ttests/test_cugeo.py\t-\t-\n")
        status, out, _ = self.ingest(run)
        self.assertEqual(status, 0, out)
        gate = {row["suite"]: row for row in self.rows("gate")}
        self.assertEqual({suite: (row["status"], row["duration_s"], row["lane"], row["failure_class"],
                                  row["retried"]) for suite, row in gate.items()}, {
            "cargo-fmt": ("PASS", 2.0, "cpu", None, None),
            "ctest-cugeo-geometry-cuda": ("FAIL", 1938.0, "gpu1", "exit-8", ["slow_a", "slow_b"]),
            "descriptor-ctest": ("SKIP", 1.0, "cpu", "skip", None),
            "tier2": ("FAIL", None, None, "no-result", None)})
        row = gate["cargo-fmt"]
        self.assertEqual((row["run_id"], row["origin"], row["area"], row["commit"], row["tier"], row["host"],
                          row["gpu_name"], row["started_at"], row["ended_at"]),
                         ("train-3/run1", "train", "train-3", SHA_C, "merge", "workstation", None,
                          datetime(2026, 2, 3, 10, 0, tzinfo=timezone.utc),
                          datetime(2026, 2, 3, 12, 30, tzinfo=timezone.utc)))
        self.assertEqual(sorted((row["test"], row["status"], row["test_tier"], row["detail"])
                                for row in self.rows("test")),
                         [("tests.test_cugeo.A.test_ok", "pass", "merge", None),
                          ("tests.test_cugeo.A.test_slow", "skip", "nightly", "nightly tier")])

    def test_a_gate_run_keeps_the_tests_of_both_its_retry_lines(self) -> None:
        run = self.train("train-3", "run1", [
            "PASS ctest-cugeo-geometry-cuda (20 s)",
            "TIMEOUT ctest-cugeo-geometry-cuda (retried once): slow_test shared_test log=/logs/ctest.log",
            "SANITIZER ATTACH RETRY ctest-cugeo-geometry-cuda (retried once): attach_test shared_test "
            "log=/logs/ctest.LastTest.log"])
        self.assertEqual(self.ingest(run)[0], 0)
        [row] = self.rows("gate")
        self.assertEqual(row["retried"], ["slow_test", "shared_test", "attach_test"],
                         "every test either retry line names, once")

    def test_a_crashed_case_keeps_its_latest_attempts_memory(self) -> None:
        run = self.train("train-3", "run1", ["PASS tier2 (5 s)"])
        bench = run / "tier2"
        bench.mkdir()
        (bench / "results.tsv").write_text(results_tsv([case_row("q1", "sf1", "", outcome="crash", runs=0)]))
        attempt(bench / "runs/sf1", "q1", "", "2026-02-03T10:30:00", 4096, 1 << 30)
        self.assertEqual(self.ingest(run)[0], 0)
        [row] = self.rows("spatialbench")
        self.assertEqual((row["outcome"], row["runs"], row["e2e_ms"]), ("crash", 0, None))
        self.assertEqual((row["peak_device_bytes"], row["device_free_bytes"]), (4096, 1 << 30),
                         "an attempt without a successful timing still reports its profile")
        self.assertIsNone(row["device_memory_limit_bytes"], "a run under no limit records none")

    def test_an_empty_ctest_junit_of_a_failed_suite_keeps_the_failure(self) -> None:
        run = self.train("train-3", "run1", ["FAIL ctest-cugeo-geometry-cuda rc=8 log=/logs/ctest-cugeo-geometry-cuda.log"])
        (run / "ctest-cugeo-geometry-cuda.junit.xml").write_text(EMPTY_CTEST_JUNIT)
        status, out, _ = self.ingest(run)
        self.assertEqual((status, out), (0, f"INGESTED {run} spatialbench=0 test=0 gate=1\n"))
        self.assertEqual([(row["suite"], row["status"], row["failure_class"]) for row in self.rows("gate")],
                         [("ctest-cugeo-geometry-cuda", "FAIL", "exit-8")])


class IdempotenceTests(HistoryTest):
    def test_ingesting_a_run_again_adds_no_rows_and_replaces_what_changed(self) -> None:
        run = self.train("train-3", "run1", ["PASS tier2 (5 s)"], cases={"q1": "10", "q2": "20"})
        for _ in range(2):
            self.assertEqual(self.ingest(run)[0], 0)
        files = self.parquet_files()
        self.assertEqual((len(self.rows("gate")), len(self.rows("spatialbench")), len(files)), (1, 2, 2))
        with (run.parent / "run1.summary").open("a") as summary:
            summary.write("PASS cargo-fmt (2 s)\n")
        self.assertEqual(self.ingest(run)[0], 0)
        self.assertEqual([row["suite"] for row in self.rows("gate")], ["cargo-fmt", "tier2"])
        self.assertEqual((len(self.rows("spatialbench")), self.parquet_files()), (2, files))
        (run / "ctest-cugeo-geometry-cuda.junit.xml").write_text(CTEST_JUNIT)
        self.assertEqual(self.ingest(run)[0], 0)
        self.assertEqual(len(self.rows("test")), 4)
        (run / "ctest-cugeo-geometry-cuda.junit.xml").unlink()
        self.assertEqual(self.ingest(run)[0], 0)
        self.assertEqual(self.parquet_files(), files, "a source the run no longer holds leaves no rows")

    def test_backfill_twice_keeps_one_copy_and_lists_what_it_did_not_ingest(self) -> None:
        self.train("train-3", "run1", ["PASS cargo-fmt (2 s)", "all-suites=0"])
        (self.planning / "trains/train-3/run1b").mkdir()
        self.train("train-4", "run2", ["PASS cargo-fmt (3 s)"])
        refused = self.train("train-4", "run1", ["PASS cargo-fmt (2 s)", "a note someone wrote"])
        for _ in range(2):
            status, out, _ = self.history("--host", "workstation", "backfill", str(self.planning))
            self.assertEqual(status, 1, out)
            self.assertIn(f"REFUSE {refused}: ", out)
            self.assertIn(f"IGNORED {self.planning / 'trains/train-3/run1b'}: ", out)
            self.assertTrue(out.endswith("backfill: runs=2 refused=1 ignored=1 spatialbench=0 test=0 gate=2\n"), out)
        self.assertEqual(sorted((row["host"], row["run_id"]) for row in self.rows("gate")),
                         [("workstation", "train-3/run1"), ("workstation", "train-4/run2")])

    def test_backfill_of_a_directory_without_trains_is_a_usage_error(self) -> None:
        self.planning.mkdir()
        status, _, err = self.history("backfill", str(self.planning))
        self.assertEqual(status, 2)
        self.assertIn("holds no trains/", err)

    def test_a_gate_run_ingested_under_another_host_moves_there(self) -> None:
        run = self.train("train-3", "run1", ["PASS cargo-fmt (1 s)"])
        self.assertEqual(self.history("--host", "host-a", "ingest", str(run))[0], 0)
        self.assertEqual(self.history("--host", "host-b", "ingest", str(run))[0], 0)
        self.assertEqual([path.relative_to(self.root).parts[:2] for path in self.parquet_files()],
                         [("kind=gate", "host=host-b")])

    def run_with_history(self) -> tuple[Path, list[Path], dict[str, list[dict]]]:
        run = self.train("train-3", "run1", ["FAIL ctest-cugeo-geometry-cuda rc=8 log=/logs/ctest.log", "PASS tier2 (5 s)"],
                         cases={"q1": "10"})
        (run / "ctest-cugeo-geometry-cuda.junit.xml").write_text(CTEST_JUNIT)
        self.assertEqual(self.ingest(run)[0], 0)
        return run, self.parquet_files(), {kind: self.rows(kind) for kind in results_history.SCHEMAS}

    def assert_kept(self, files: list[Path], rows: dict[str, list[dict]]) -> None:
        self.assertEqual(sorted(path for path in self.root.rglob("*") if path.is_file()), files,
                         "the prior files stay, with no staged or backup file beside them")
        self.assertEqual({kind: self.rows(kind) for kind in results_history.SCHEMAS}, rows)

    def test_a_run_that_cannot_be_converted_keeps_its_prior_rows(self) -> None:
        run, files, rows = self.run_with_history()
        (run / "tier2/results.tsv").write_text(results_tsv([case_row("q1", "sf1", "10") | {"rows": 2**64}]))
        status, out, _ = self.ingest(run)
        self.assertEqual(status, 1, out)
        self.assertTrue(out.startswith(f"REFUSE {run}: "), out)
        self.assert_kept(files, rows)

    def test_a_failed_publication_keeps_the_prior_run(self) -> None:
        run, files, rows = self.run_with_history()
        (run / "tier2/results.tsv").write_text(results_tsv([case_row("q1", "sf1", "20")]))
        (run / "ctest-cugeo-geometry-cuda.junit.xml").unlink()
        replace = os.replace

        def fail_on_the_gate_file(source, target):
            if str(source).endswith(".tmp") and "kind=gate" in str(target):
                raise OSError(28, "No space left on device")
            return replace(source, target)

        with mock.patch.object(results_history.os, "replace", fail_on_the_gate_file):
            with self.assertRaises(OSError), redirect_stdout(io.StringIO()):
                results_history.main(["--root", str(self.root), "--host", "workstation", "ingest", str(run)])
        self.assert_kept(files, rows)


class RefusalTests(HistoryTest):
    """Each unrecognised input refuses its run, which then writes nothing."""

    def refuses(self, run: Path, reason: str) -> None:
        status, out, _ = self.ingest(run)
        self.assertEqual(status, 1, out)
        self.assertTrue(out.startswith(f"REFUSE {run}: "), out)
        self.assertIn(reason, out)
        self.assertEqual(self.parquet_files(), [])

    def gate_run(self, summary: list[str] | None = None, **kwargs) -> Path:
        return self.train("train-4", "run1", summary or ["PASS ctest-cugeo-geometry-cuda (1 s)"], **kwargs)

    def test_an_unknown_summary_line(self) -> None:
        self.refuses(self.gate_run(["PASS cargo-fmt (2 s)", "The run1 failure was a flake."]),
                     "unrecognised summary line")

    def test_a_junit_status_or_form_it_does_not_know(self) -> None:
        run = self.gate_run()
        junit = run / "ctest-cugeo-geometry-cuda.junit.xml"
        junit.write_text(CTEST_JUNIT.replace('status="disabled"', 'status="flaky"'))
        self.refuses(run, "unknown ctest status 'flaky'")
        junit.write_text(CTEST_JUNIT.replace(' status="disabled"', ""))
        self.refuses(run, "off: no ctest status")
        junit.write_text('<testsuite name="python-api" tests="1"><testcase classname="test_cugeo.A" name="test_ok" />'
                         '</testsuite>')
        self.refuses(run, "test_ok: no ctest status")
        junit.write_text("<testsuites><testsuite/></testsuites>")
        self.refuses(run, "not a testsuite")

    def test_a_results_table_with_another_header(self) -> None:
        run = self.gate_run(cases={"q1": "10"})
        results = run / "tier2/results.tsv"
        results.write_text(results.read_text().replace("\tdetail\n", "\tdetail\tnew_column\n", 1))
        self.refuses(run, "header")

    def test_a_test_record_with_an_unknown_outcome(self) -> None:
        run = self.gate_run(["PASS python-api (2 s)"])
        (run / "python-api.tests.tsv").write_text("# root: /checkout\ntest\ttier\toutcome\tdetail\tfile\tseconds\texempt\n"
                                                  "tests.a\tmerge\txfail\t-\t-\t-\t-\n")
        self.refuses(run, "unknown outcome 'xfail'")

    def test_a_passed_tier2_without_its_results(self) -> None:
        run = self.gate_run(["PASS tier2 (1 s)"], cases={"q1": "1"})
        (run / "tier2/results.tsv").unlink()
        self.refuses(run, "tier2 passed but tier2/results.tsv is missing")

    def test_an_empty_ctest_junit_of_a_suite_that_passed(self) -> None:
        run = self.gate_run()
        (run / "ctest-cugeo-geometry-cuda.junit.xml").write_text(EMPTY_CTEST_JUNIT)
        self.refuses(run, "no testcase")

    def test_a_summary_without_an_outcome(self) -> None:
        self.refuses(self.gate_run(["tier merge; ctest labels ^tier:(merge)$; logs /logs"]), "no result line")

    def test_a_summary_without_an_outcome_keeps_the_prior_run(self) -> None:
        run = self.gate_run()
        self.assertEqual(self.ingest(run)[0], 0)
        files = self.parquet_files()
        (run.parent / "run1.summary").write_text("")
        self.assertEqual(self.ingest(run)[0], 1)
        self.assertEqual(self.parquet_files(), files)

    def test_a_directory_not_beside_a_summary_and_a_commit_that_is_not_one(self) -> None:
        stray = self.work / "logs"
        stray.mkdir()
        (stray / "summary").write_text("PASS cargo-fmt (1 s)\n")
        self.refuses(stray, "is not a gate run")
        run = self.gate_run(["PASS cargo-fmt (2 s)"], sha="HEAD")
        self.refuses(run, "is not a 40-hex commit")

    def test_an_unparseable_profile_event(self) -> None:
        run = self.gate_run(cases={"q1": "10"})
        with (run / "tier2/runs/sf1/q1.err").open("a") as err:
            err.write('{"cugeo_geometry_cudf_query_profile":1,"stage":"device_mem\n')
        self.refuses(run, "unparseable profile event")

    def test_no_history_root_is_a_usage_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(results_history.main(["ingest", str(self.work)]), 2)
        self.assertIn("CUGEO_RESULTS_HISTORY", err.getvalue())


class QueryTests(HistoryTest):
    def setUp(self) -> None:
        super().setUp()
        runs = [(SHA_A, "train-1", {"q1": "100", "q2": "50"}, "FAIL"),
                (SHA_B, "train-2", {"q1": "130", "q2": "52"}, "FAIL"),
                (SHA_C, "train-3", {"q1": "200", "q2": "90"}, "PASS")]
        for day, (sha, train, cases, sdk) in enumerate(runs):
            run = self.train(train, "run1", [f"{sdk} ctest-cugeo-geometry-cuda rc=8 log=/logs/ctest.log" if sdk == "FAIL"
                                             else "PASS ctest-cugeo-geometry-cuda (1 s)"], sha=sha, cases=cases,
                             started=GATE_START + timedelta(days=day))
            junit = CTEST_JUNIT if sdk == "FAIL" else CTEST_JUNIT.replace('status="fail"', 'status="run"')
            (run / "ctest-cugeo-geometry-cuda.junit.xml").write_text(junit)
        self.assertEqual(self.history("--host", "host-a", "backfill", str(self.planning))[0], 0)
        other = self.train("train-4", "run1", ["PASS ctest-cugeo-geometry-cuda (1 s)"], cases={"q1": "1000"},
                           started=GATE_START + timedelta(days=3))
        self.assertEqual(self.ingest(other, "host-b")[0], 0)

    def test_a_cases_history_on_one_host_in_run_order(self) -> None:
        status, rows = self.query("history", "--host", "host-a", "--case", "q1", "--scale", "sf1")
        self.assertEqual(status, 0)
        self.assertEqual([(row["commit"], row["e2e_ms"], row["peak_device_bytes"]) for row in rows],
                         [(SHA_A, "100.0", "4096"), (SHA_B, "130.0", "4096"), (SHA_C, "200.0", "4096")])
        status, rows = self.query("history", "--host", "host-a", "--test", "fails")
        self.assertEqual([(row["commit"], row["status"]) for row in rows],
                         [(SHA_A, "fail"), (SHA_B, "fail"), (SHA_C, "pass")])

    def drop_limit_column(self, files: list[Path]) -> None:
        for path in files:
            table = pq.read_table(path)
            pq.write_table(table.drop_columns(["device_memory_limit_bytes"]), path)

    def test_history_written_before_the_limit_column_reads_it_as_null(self) -> None:
        files = [path for path in self.parquet_files() if "kind=spatialbench" in str(path)]
        self.drop_limit_column(files)
        status, rows = self.query("history", "--host", "host-a", "--case", "q1", "--scale", "sf1")
        self.assertEqual(status, 0)
        self.assertEqual([(row["commit"], row["peak_device_bytes"], row["device_memory_limit_bytes"]) for row in rows],
                         [(SHA_A, "4096", ""), (SHA_B, "4096", ""), (SHA_C, "4096", "")])

    def test_history_of_files_with_and_without_the_limit_column_reads_both(self) -> None:
        files = [path for path in self.parquet_files() if "kind=spatialbench" in str(path)]
        self.drop_limit_column(files[:1])
        status, rows = self.query("history", "--host", "host-a", "--case", "q1", "--scale", "sf1")
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 3)

    def test_regressions_against_the_previous_run_on_the_same_host(self) -> None:
        status, rows = self.query("regressions", "--host", "host-a", "--percent", "50")
        self.assertEqual(status, 0)
        self.assertEqual([(row["case_id"], row["previous_commit"], row["commit"], row["percent"]) for row in rows],
                         [("q2", SHA_B, SHA_C, "73.1"), ("q1", SHA_B, SHA_C, "53.8")])
        status, rows = self.query("regressions", "--host", "host-a", "--percent", "60")
        self.assertEqual([row["case_id"] for row in rows], ["q2"])
        status, rows = self.query("regressions", "--host", "host-a", "--percent", "20", "--all")
        self.assertEqual([(row["case_id"], row["commit"]) for row in rows],
                         [("q1", SHA_B), ("q2", SHA_C), ("q1", SHA_C)])
        status, rows = self.query("regressions", "--host", "host-a", "--percent", "80")
        self.assertEqual((status, rows), (1, []))

    def test_first_and_last_failure_by_test(self) -> None:
        status, rows = self.query("failures", "--host", "host-a")
        self.assertEqual(status, 0)
        self.assertEqual([(row["suite"], row["test"], row["failed_runs"], row["first_commit"], row["last_commit"],
                           row["latest_status"]) for row in rows], [("ctest-cugeo-geometry-cuda", "fails", "2", SHA_A, SHA_B, "pass")])
        status, rows = self.query("failures", "--gate")
        self.assertEqual([(row["host"], row["suite"], row["first_commit"], row["last_commit"]) for row in rows],
                         [("host-a", "ctest-cugeo-geometry-cuda", SHA_A, SHA_B)])


if __name__ == "__main__":
    unittest.main()
