# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The forced-generic differential of tools/live_tests.py runs in one gpu_run slot under its timeout, and its
runs under live_tests.py's host-memory cap."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import live_tests  # noqa: E402

# A stand-in run.py: records the GPU hold and the host-memory cap it ran under, then exits with $STUB_EXIT or, for "hang", runs 10 s.
STUB = """import os, pathlib, sys, time
pathlib.Path(os.environ["STUB_HELD"]).write_text(os.environ.get("CUGEO_GPU_HELD", ""))
pathlib.Path(os.environ["STUB_HELD"] + ".cap").write_text(os.environ.get("SBR_MEM_MAX", ""))
if os.environ["STUB_EXIT"] == "hang":
    time.sleep(10)
sys.exit(int(os.environ["STUB_EXIT"]))
"""


class DifferentialTests(unittest.TestCase):
    def differential(self, stub_exit: str, timeout: int) -> tuple[tuple[str, str, str], Path, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        root = tmp / "root"
        (root / "tools/spatialbench_generalization").mkdir(parents=True)
        shutil.copy2(ROOT / "tools/gpu_run", root / "tools/gpu_run")
        (root / "tools/spatialbench_generalization/run.py").write_text(STUB)
        (tmp / "data/sf1/trip").mkdir(parents=True)
        (tmp / "locks").mkdir()
        (tmp / "logs").mkdir()
        args = argparse.Namespace(sf1=tmp / "data/sf1", differential_timeout=timeout, case_timeout=60, refs=None,
                                  memory_max="40G")
        environ = {key: value for key, value in os.environ.items() if key != "CUGEO_GPU_HELD"}
        env = environ | {"CUGEO_GPU_LOCK_DIR": str(tmp / "locks"), "STUB_EXIT": stub_exit,
                         "STUB_HELD": str(tmp / "held")}
        with mock.patch.object(live_tests, "ROOT", root), \
                mock.patch.object(live_tests, "GPU_RUN", root / "tools/gpu_run"), \
                contextlib.redirect_stdout(io.StringIO()):
            result = live_tests.differential("forced_generic_differential::sf1", "sf1", "/bin/true", env, args,
                                             tmp / "logs", "merge")
        return result, tmp / "held", tmp / "logs/forced_generic_differential.sf1.log"

    def test_the_differential_runs_in_one_slot_of_device_0(self) -> None:
        result, held, _ = self.differential("0", 3600)
        self.assertEqual(result, ("PASS", "forced_generic_differential::sf1", ""))
        self.assertIn('"device": "0"', held.read_text())
        self.assertIn('"slots": [0]', held.read_text())
        self.assertEqual(Path(f"{held}.cap").read_text(), "40G")

    def test_a_differential_that_reaches_its_timeout_fails_as_a_timeout(self) -> None:
        result, held, log = self.differential("hang", 1)
        self.assertTrue(held.exists())
        self.assertEqual(result, ("FAIL", "forced_generic_differential::sf1", f"timeout after 1s; log {log}"))

    def test_a_differential_that_fails_reports_its_exit_status(self) -> None:
        result, _, log = self.differential("3", 3600)
        self.assertEqual(result[:2], ("FAIL", "forced_generic_differential::sf1"))
        self.assertTrue(result[2].startswith(f"exit 3; log {log}"), result[2])


class LiveResultTests(unittest.TestCase):
    def test_failed_release_build_retains_cargo_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cargo_log = Path(temporary) / "cargo.jsonl"
            output = subprocess.CompletedProcess(["cargo"], 1, '{"reason":"compiler-artifact"}\n')
            with mock.patch.object(live_tests.subprocess, "run", return_value=output), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    live_tests.build({}, cargo_log)
            self.assertEqual(cargo_log.read_text(), output.stdout)

    def live_result(self, output: str, exit_code: int = 0) -> str:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prerequisite = root / "required"
            prerequisite.touch()
            logs = root / "logs"
            binary = {"name": "postgis_live", "path": "/bin/true", "package": str(ROOT)}
            def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
                kwargs["stdout"].write(output)
                return subprocess.CompletedProcess(command, exit_code)

            with mock.patch.object(sys, "argv", ["live_tests.py", "--filter", "postgis_live::",
                                                "--log-dir", str(logs)]), \
                    mock.patch.object(live_tests.memory_cap, "owner", return_value="scope"), \
                    mock.patch.object(live_tests, "prerequisites", return_value={
                        name: str(prerequisite) for name in live_tests.REQUIRED}), \
                    mock.patch.object(live_tests, "build", return_value=([binary], None)), \
                    mock.patch.object(live_tests, "ignored_tests", return_value=["reference_absent"]), \
                    mock.patch.object(live_tests, "ignore_reasons", return_value={"reference_absent": "live: docker"}), \
                    mock.patch.object(live_tests, "DIFFERENTIAL_SCALES", {}), \
                    mock.patch.object(live_tests.subprocess, "run", side_effect=run), \
                    contextlib.redirect_stdout(io.StringIO()):
                live_tests.main()
            status = json.loads((logs / "summary.json").read_text())[0]["status"]
            self.assertEqual((logs / "listing.tsv").read_text(), "postgis_live::reference_absent\tmerge\n")
            return status

    def test_skip_requires_the_selected_test_prefix_or_a_standalone_marker(self) -> None:
        summary = "test result: ok. 1 passed; 0 failed; 0 ignored\n"
        for line, expected in (("test reference_absent ... SKIP: absent\n", "SKIP"),
                               ("SKIP: absent\n", "SKIP"),
                               ("test another ... SKIP: absent\n", "PASS"),
                               ("unrelated SKIP: absent\n", "PASS")):
            with self.subTest(line=line):
                self.assertEqual(self.live_result(line + summary), expected)

    def test_failure_takes_precedence_over_skip(self) -> None:
        skip = "test reference_absent ... SKIP: absent\n"
        self.assertEqual(self.live_result(skip + "test result: FAILED. 0 passed; 1 failed\n"), "FAIL")
        self.assertEqual(self.live_result(skip + "test result: ok. 1 passed; 0 failed\n", 1), "FAIL")

    def test_caught_panic_and_printed_failure_do_not_override_success(self) -> None:
        output = ("test reference_absent ... \nthread 'reference_absent' panicked at probe.rs:3:5:\n"
                  "caught panic\ntest reference_absent ... FAILED\nok\n"
                  "test result: ok. 1 passed; 0 failed; 0 ignored\n")
        self.assertEqual(self.live_result(output), "PASS")

    def test_missing_required_prerequisite_refuses_run(self) -> None:
        with mock.patch.object(sys, "argv", ["live_tests.py"]), \
                mock.patch.object(live_tests, "prerequisites", return_value={}), \
                mock.patch.object(live_tests, "build") as build, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(live_tests.main(), 2)
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
