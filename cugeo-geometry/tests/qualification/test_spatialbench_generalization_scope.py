# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SpatialBench generalization runner's host-memory cap.

Owns: run.py's stop when no cap holds a run or a run's scope cannot be created, the files a stopped case leaves, and
the attribution of a signal kill to the scope's cap, to an OOM kill from outside the cap, or to an unknown cause from
the scope's own memory.events, for the engine runs (run_engine, cmd_run) and the reference runs (reference). A fake systemd-run on
PATH stands in for the user service manager, a temporary directory for the cgroup file system, and stand-in scripts
for the engines. Does not own the rest of the grading (test_spatialbench_generalization_run.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spatialbench_generalization_run import patch_reference_roots  # noqa: E402

SPEC = importlib.util.spec_from_file_location("sbg_run_scope", ROOT / "tools/spatialbench_generalization/run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)

BUS_ERROR = "Failed to connect to bus: Connection refused"
# memory.events counts of a scope: its limit reached and the kill that followed; a kill the scope counted without
# its limit reached (a system-wide OOM killer); no event; limit hits that reclaim absorbed, with no kill.
CAP = {"max": 37, "oom": 1, "oom_kill": 1}
OUTSIDE = {"oom_kill": 1}
NEITHER = {"max": 0}
LIMIT_HIT_ONLY = {"max": 1480}
# systemd-run --user --scope -q -p X -p Y... CMD...: fails when $FAKE/bus-down exists, else notes its properties in
# $FAKE/properties and execs CMD in the caller's cgroup, as the real systemd-run does after creating the scope.
SYSTEMD_RUN = f"""#!/bin/sh
echo called >>"$FAKE/systemd-run.calls"
if [ -e "$FAKE/bus-down" ]; then echo "{BUS_ERROR}" >&2; exit 1; fi
while [ $# -gt 0 ]; do
  case $1 in
    -p) echo "$2" >>"$FAKE/properties"; shift 2 ;;
    --user|--scope|-q) shift ;;
    *) break ;;
  esac
done
exec "$@"
"""
# The engine of one run, by $FAKE/engine: "kill" writes a line to its standard error and kills itself with SIGKILL,
# "segv" the same with SIGSEGV, "stop" kills itself with SIGTERM (how systemd ends a scope after an OOM kill), "fail"
# exits 1, "wait" notes its pid and sleeps, "trap" notes its pid and ignores SIGTERM, "mask" notes its ignored
# signals, "score" notes its own oom_score_adj and its parent's, else it succeeds. The case named by $FAKE/bus-dies-after loses the bus
# once it finishes.
ENGINE = """#!/bin/sh
case $(cat "$FAKE/engine") in
  kill) echo partial >&2; kill -9 $$ ;;
  segv) echo partial >&2; kill -11 $$ ;;
  stop) kill -15 $$ ;;
  fail) echo "engine error" >&2; exit 1 ;;
  wait) echo $$ >"$FAKE/engine.pid"; exec sleep 60 ;;
  trap) echo $$ >"$FAKE/engine.pid"; trap '' TERM; n=0; while [ $n -lt 100 ]; do sleep 0.1; n=$((n + 1)); done ;;
  mask) grep SigIgn /proc/$$/status >"$FAKE/sigign"; exit 0 ;;
  score) cat /proc/$$/oom_score_adj >"$FAKE/child.score"; cat /proc/$PPID/oom_score_adj >"$FAKE/waiter.score"; exit 0 ;;
esac
printf 'x\\n1\\n'
grep -q "$(basename "${2%.sql}")" "$FAKE/bus-dies-after" 2>/dev/null && touch "$FAKE/bus-down"
exit 0
"""
# The reference worker's `uv run ... python -c WORKER ENGINE ...`: killed, or failing, by $FAKE/engine.
UV = """#!/bin/sh
case $(cat "$FAKE/engine") in
  kill) kill -9 $$ ;;
  fail) echo "worker error" >&2; exit 1 ;;
esac
exit 0
"""


class ScopeFixture(unittest.TestCase):
    CASES = ("c1", "c2", "c3")

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.fake = self.dir / "fake"
        bin_dir = self.dir / "bin"
        locks = self.dir / "locks"
        for directory in (self.fake, bin_dir, locks):
            directory.mkdir()
        for name, script in (("systemd-run", SYSTEMD_RUN), ("cugeo-geometry-query", ENGINE), ("uv", UV)):
            (bin_dir / name).write_text(script)
            (bin_dir / name).chmod(0o755)
        self.engine_mode("ok")
        environment = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE": str(self.fake),
                       "CUGEO_GEOMETRY_QUERY": str(bin_dir / "cugeo-geometry-query"), "CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent",
                       "CUGEO_GPU_LOCK_DIR": str(locks)}
        patcher = mock.patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("CUGEO_GPU_HELD", None)
        root = patch_reference_roots(self, run)
        self.cases = root / "cases"
        for cid in self.CASES:
            d = self.cases / "novel" / cid
            d.mkdir(parents=True)
            (d / "query.sql").write_text("SELECT x FROM trip\n")
            (d / "case.toml").write_text('parent = "none"\nclass = "novel"\n\n[compare]\noracle = "none"\n')
        self.cgroups = self.dir / "cgroups"
        for name, value in (("CASES", self.cases), ("CGROUP_ROOT", str(self.cgroups))):
            patcher = mock.patch.object(run, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.out = self.dir / "out"

    def events(self, **counts: int) -> None:
        """The memory.events of the cgroup the stand-in scope runs in (the test's own), with `counts` over zeros;
        none at all when no count is given."""
        own = next((line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")), "")
        events = Path(f"{self.cgroups}{own}/memory.events")
        events.parent.mkdir(parents=True, exist_ok=True)
        events.unlink(missing_ok=True)
        if counts:
            names = ("low", "high", "max", "oom", "oom_kill", "oom_group_kill")
            events.write_text("".join(f"{name} {counts.get(name, 0)}\n" for name in names))

    def engine_mode(self, mode: str) -> None:
        (self.fake / "engine").write_text(mode)

    def flag(self, name: str, present: bool = True) -> None:
        (self.fake / name).unlink(missing_ok=True)
        if present:
            (self.fake / name).touch()

    def calls(self, tool: str) -> list[str]:
        path = self.fake / f"{tool}.calls"
        return path.read_text().splitlines() if path.exists() else []

    def grade(self) -> tuple[int | str | None, str]:
        """`run.py run` over every case at sf1 as the nightly runs it; its exit status and standard error."""
        argv = ["run", "--scale", "sf1", "--out", str(self.out), "--no-ref", "--timeout", "60"]
        error = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(error):
            try:
                run.main(argv)
            except SystemExit as stop:
                return stop.code, error.getvalue()
        return None, error.getvalue()

    def metas(self) -> dict[str, dict]:
        return {p.name.removesuffix(".meta.json"): json.loads(p.read_text())
                for p in sorted((self.out / "runs" / "sf1").glob("*.meta.json"))}


# Tier: every merge (CPU only; fake systemd-run, stand-in engines).
class EngineScopeTests(ScopeFixture):
    def test_a_scope_that_cannot_be_created_stops_the_grade_with_one_infrastructure_failure(self) -> None:
        self.flag("bus-down")
        code, error = self.grade()
        self.assertEqual(code, run.INFRASTRUCTURE_EXIT)
        self.assertIn("infrastructure failure", error)
        self.assertIn("c1 at sf1", error)
        self.assertIn(BUS_ERROR, error)
        self.assertEqual(self.metas(), {})
        self.assertEqual(len(self.calls("systemd-run")), 1)

    def test_without_a_container_cap_or_systemd_run_the_grade_is_refused_before_any_engine_runs(self) -> None:
        (self.dir / "bin" / "systemd-run").unlink()
        with mock.patch.dict(os.environ, {"PATH": str(self.dir / "bin")}):
            code, error = self.grade()
        self.assertEqual(code, run.INFRASTRUCTURE_EXIT)
        self.assertIn("infrastructure failure: missing capability: ", error)
        self.assertIn("systemd-run is not on PATH", error)
        self.assertEqual(self.metas(), {})

    def test_a_scope_lost_after_finished_cases_keeps_them_and_records_no_further_case(self) -> None:
        (self.fake / "bus-dies-after").write_text("c1")
        code, error = self.grade()
        self.assertEqual(code, run.INFRASTRUCTURE_EXIT)
        self.assertIn("c2 at sf1", error)
        self.assertEqual({cid: meta["engine"]["rc"] for cid, meta in self.metas().items()}, {"c1": 0})
        self.assertEqual(len(self.calls("systemd-run")), 2)

    def test_an_engine_that_exits_nonzero_inside_its_scope_is_a_crash_and_the_grade_goes_on(self) -> None:
        self.engine_mode("fail")
        code, _ = self.grade()
        self.assertIsNone(code)
        metas = self.metas()
        self.assertEqual(sorted(metas), list(self.CASES))
        for cid, meta in metas.items():
            self.assertEqual(meta["status"], "crash", cid)
            self.assertTrue(meta["detail"].startswith("rc=1: "), meta["detail"])

    def test_a_kill_is_named_from_the_scope_s_own_events(self) -> None:
        self.engine_mode("kill")
        for events, detail in ((CAP, f"oom@{run.MEM_MAX} host memory cap (rc=137)"),
                               (OUTSIDE, "OOM kill from outside the cap (rc=137)"),
                               (NEITHER, "killed by signal 9; cause unknown (rc=137)"),
                               (LIMIT_HIT_ONLY, "killed by signal 9; cause unknown (rc=137)"),
                               ({}, "killed by signal 9; cause unknown (rc=137)")):
            with self.subTest(events=events):
                self.events(**events)
                shutil.rmtree(self.out, ignore_errors=True)
                code, _ = self.grade()
                self.assertIsNone(code)
                self.assertEqual({cid: (m["status"], m["detail"]) for cid, m in self.metas().items()},
                                 {cid: ("crash", detail) for cid in self.CASES})

    def test_any_signal_that_ends_a_scope_whose_limit_was_reached_is_named_for_the_cap(self) -> None:
        self.engine_mode("stop")
        for events, detail in ((CAP, f"oom@{run.MEM_MAX} host memory cap (rc=143)"), (NEITHER, "rc=143: ")):
            with self.subTest(events=events):
                self.events(**events)
                shutil.rmtree(self.out, ignore_errors=True)
                self.grade()
                self.assertEqual({m["detail"][:len(detail)] for m in self.metas().values()}, {detail})

    def test_the_events_matter_only_to_a_run_a_signal_ended(self) -> None:
        self.engine_mode("fail")
        self.events(**CAP)
        self.grade()
        self.assertEqual({m["detail"][:5] for m in self.metas().values()}, {"rc=1:"})

    def test_the_scope_is_limited_and_survives_an_oom_kill_to_record_its_events(self) -> None:
        self.grade()
        self.assertEqual(set((self.fake / "properties").read_text().split()),
                         {f"MemoryMax={run.memory_cap.size_bytes(run.MEM_MAX)}", "MemorySwapMax=0",
                          "OOMPolicy=continue"})

    def test_a_signal_kill_leaves_the_engine_s_standard_error_as_it_wrote_it(self) -> None:
        for mode in ("kill", "segv"):
            with self.subTest(mode=mode):
                self.engine_mode(mode)
                shutil.rmtree(self.out, ignore_errors=True)
                self.grade()
                self.assertEqual({(self.out / "runs" / "sf1" / f"{cid}.err").read_text() for cid in self.CASES},
                                 {"partial\n"})

    def test_a_signal_to_gpu_run_ends_the_engine_before_the_slot_is_released(self) -> None:
        self.engine_mode("wait")
        command = run.scoped(60, [str(self.dir / "bin" / "cugeo-geometry-query")], self.dir / "scope")
        gpu_run = subprocess.Popen([str(run.GPU_RUN), "--", *command])
        self.addCleanup(gpu_run.kill)
        pid_file = self.fake / "engine.pid"
        deadline = time.monotonic() + 30
        while not pid_file.exists() or not pid_file.read_text().strip():
            self.assertLess(time.monotonic(), deadline, "the engine never started")
            time.sleep(0.02)
        engine = int(pid_file.read_text())
        self.addCleanup(lambda: os.kill(engine, signal.SIGKILL) if self.alive(engine) else None)
        gpu_run.terminate()
        gpu_run.wait(timeout=30)
        self.assertFalse(self.alive(engine))

    def test_the_waiter_outlives_timeout_s_term_so_that_its_kill_after_fires(self) -> None:
        self.engine_mode("trap")
        with mock.patch.object(run, "KILL_AFTER", 1):
            command = run.scoped(1, [str(self.dir / "bin" / "cugeo-geometry-query")], self.dir / "scope")
        started = time.monotonic()
        status = subprocess.run(command, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        engine = int((self.fake / "engine.pid").read_text())
        self.addCleanup(lambda: os.kill(engine, signal.SIGKILL) if self.alive(engine) else None)
        self.assertGreaterEqual(time.monotonic() - started, 2.0)
        self.assertEqual(run.memory_cap.exit_signal(status), signal.SIGKILL)
        self.assertFalse(self.alive(engine))

    def test_the_engine_inherits_no_signal_the_waiter_handles(self) -> None:
        self.engine_mode("mask")
        handled = sum(1 << (number - 1) for number in
                      (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM))
        ignored = {}
        engine = [str(self.dir / "bin" / "cugeo-geometry-query")]
        for label, command in (("direct", ["timeout", f"--kill-after={run.KILL_AFTER}", "60", *engine]),
                               ("scoped", run.scoped(60, engine, self.dir / "scope"))):
            (self.fake / "sigign").unlink(missing_ok=True)
            subprocess.run(command, check=True, timeout=30)
            ignored[label] = int((self.fake / "sigign").read_text().split()[1], 16) & handled
        self.assertEqual(ignored["scoped"], ignored["direct"])

    def test_the_engine_runs_with_the_highest_oom_score_and_the_waiter_keeps_its_own(self) -> None:
        self.engine_mode("score")
        own = Path("/proc/self/oom_score_adj").read_text()
        subprocess.run(run.scoped(60, [str(self.dir / "bin" / "cugeo-geometry-query")], self.dir / "scope"), check=True, timeout=30)
        self.assertEqual((self.fake / "child.score").read_text().strip(), "1000")
        self.assertEqual((self.fake / "waiter.score").read_text(), own)

    def test_a_waiter_that_cannot_raise_the_score_does_not_start_the_engine(self) -> None:
        self.engine_mode("score")
        marker = self.dir / "scope"
        with mock.patch.object(run, "OOM_SCORE_FILE", str(self.dir / "absent" / "oom_score_adj")):
            command = run.scoped(60, [str(self.dir / "bin" / "cugeo-geometry-query")], marker)
        done = subprocess.run(command, timeout=30, capture_output=True, text=True)
        self.assertEqual(done.returncode, 126)
        self.assertIn("cannot raise the oom_score_adj of", done.stderr)
        self.assertFalse((self.fake / "child.score").exists())
        self.assertTrue(marker.exists())

    @staticmethod
    def alive(pid: int) -> bool:
        """Whether process `pid` exists and is not a zombie."""
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    def test_a_stopped_grade_leaves_no_attempt_and_a_later_grade_runs_every_case(self) -> None:
        self.flag("bus-down")
        self.grade()
        self.assertEqual(list((self.out / "runs" / "sf1").iterdir()), [])
        self.flag("bus-down", False)
        code, _ = self.grade()
        self.assertIsNone(code)
        self.assertEqual(sorted(self.metas()), list(self.CASES))

    def test_a_scope_lost_while_a_finished_run_is_graded_leaves_no_attempt_either(self) -> None:
        reference = {"status": "ok", "rows": [], "elapsed_s": 0.0, "engine": "duckdb"}
        with mock.patch.object(run, "reference", return_value=reference), \
                mock.patch.object(run, "grade", side_effect=run.ScopeFailure("the larger-LIMIT reference")):
            code, error = self.grade()
        self.assertEqual(code, run.INFRASTRUCTURE_EXIT)
        self.assertIn("the larger-LIMIT reference", error)
        self.assertEqual(list((self.out / "runs" / "sf1").iterdir()), [])
        code, _ = self.grade()
        self.assertIsNone(code)
        self.assertEqual(sorted(self.metas()), list(self.CASES))


# Tier: every merge (CPU only; fake systemd-run, a stand-in reference worker).
class ReferenceScopeTests(ScopeFixture):
    def setUp(self) -> None:
        super().setUp()
        self.refs = self.dir / "refs"
        (self.refs / "sf1").mkdir(parents=True)
        self.case = {"id": "c", "class": "novel", "expect": "", "ref_sql": "SELECT 1", "ref_engine": "sedonadb,duckdb",
                     "tables": {}}

    def compute(self) -> dict:
        return run.reference(self.case, "sf1", self.refs, 60, True)

    def test_a_scope_that_cannot_be_created_stops_before_any_engine_runs(self) -> None:
        self.flag("bus-down")
        with self.assertRaises(run.ScopeFailure) as stop:
            self.compute()
        self.assertIn("the sedonadb reference of c at sf1", str(stop.exception))
        self.assertIn(BUS_ERROR, str(stop.exception))
        self.assertEqual(len(self.calls("systemd-run")), 1)
        self.assertEqual(list((self.refs / "sf1").iterdir()), [])

    def test_a_worker_that_fails_inside_its_scope_is_an_engine_error(self) -> None:
        self.engine_mode("fail")
        ref = self.compute()
        self.assertEqual(ref["status"], "ref-unavailable")
        self.assertEqual(ref["detail"], "sedonadb rc=1: worker error; duckdb rc=1: worker error")

    def test_a_reference_run_that_exits_leaves_only_its_cache_entry(self) -> None:
        self.engine_mode("fail")
        self.assertEqual(self.compute()["status"], "ref-unavailable")
        self.assertEqual([entry.name for entry in (self.refs / "sf1").iterdir()], ["c.fail"])

    def test_without_a_container_cap_or_systemd_run_the_reference_is_refused_before_any_engine_runs(self) -> None:
        (self.dir / "bin" / "systemd-run").unlink()
        with mock.patch.dict(os.environ, {"PATH": str(self.dir / "bin")}), \
                self.assertRaises(run.ScopeFailure) as stop:
            self.compute()
        self.assertTrue(str(stop.exception).startswith("missing capability: "), str(stop.exception))
        self.assertIn("systemd-run is not on PATH", str(stop.exception))
        self.assertEqual(list((self.refs / "sf1").iterdir()), [])

    def test_a_kill_is_named_from_the_scope_s_own_events(self) -> None:
        self.engine_mode("kill")
        for events, detail in ((CAP, f"oom@{run.MEM_MAX} (sedonadb); not cached"),
                               (OUTSIDE, "OOM kill from outside the cap (sedonadb); not cached"),
                               (NEITHER, "killed by signal 9 (sedonadb); cause unknown"),
                               (LIMIT_HIT_ONLY, "killed by signal 9 (sedonadb); cause unknown"),
                               ({}, "killed by signal 9 (sedonadb); cause unknown")):
            with self.subTest(events=events):
                self.events(**events)
                self.assertEqual(self.compute(), {"status": "ref-unavailable", "detail": detail})
                self.assertEqual(list((self.refs / "sf1").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
