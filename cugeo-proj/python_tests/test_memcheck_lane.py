# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import io
import pathlib
import re
import tempfile
import unittest
from unittest import mock

from tools.cugeo_proj_dev.qa import memcheck
from tools.cugeo_proj_dev.qa.memcheck import Run


ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN = "========= ERROR SUMMARY: 0 errors\n"
MEMORY = "========= Invalid __global__ write of size 4 bytes\n========= ERROR SUMMARY: 1 error\n"
API = "========= Program hit cudaErrorInvalidValue (error 1)\n========= ERROR SUMMARY: 1 error\n"
CONTROL_RUNS = {"none": (0, CLEAN), "memory": (99, MEMORY), "api": (99, API)}


def run_lane(control_runs: dict[tuple[str, str], tuple[int, str]]) -> tuple[int, str]:
    """Run the lane's main() over empty binaries with a fake sanitizer.

    A control run is `control_runs[(mode, stage)]`, else the run its CONTROL_CASES report requires;
    every harness run is clean with no probes.
    """
    reports = {(mode, stage): report for stage, _, mode, report in memcheck.CONTROL_CASES}

    def fake_run(sanitizer, binary, stage, options, selection, arguments=(), logs=None):
        if binary.name != memcheck.CONTROLS:
            return Run(binary.name, stage, 0, CLEAN)
        mode, pass_stage = arguments[0], stage.split()[-1]
        exit_code, output = control_runs.get((mode, pass_stage), CONTROL_RUNS[reports[(mode, pass_stage)]])
        return Run(binary.name, stage, exit_code, output)

    with tempfile.TemporaryDirectory() as build_dir:
        for name in (memcheck.CONTROLS, *memcheck.HARNESSES):
            (pathlib.Path(build_dir) / name).touch()
        stdout = io.StringIO()
        with mock.patch.object(memcheck, "_run", side_effect=fake_run), contextlib.redirect_stdout(stdout):
            status = memcheck.main(["--build-dir", build_dir])
    return status, stdout.getvalue()


class MemcheckLaneTests(unittest.TestCase):
    def test_harnesses_match_the_gpu_runner(self) -> None:
        runner = (ROOT / "tools/test-gpu.sh").read_text(encoding="utf-8")
        built = re.findall(r'^\s+"[^":]+:(cugeo_proj_\w+)"$', runner, re.MULTILINE)
        self.assertEqual(list(memcheck.HARNESSES), built)

    def test_reporting_pass_accepts_clean_run_with_skipped_probes(self) -> None:
        output = "CUDA API-error probe skipped: b\nCUDA API-error probe skipped: a\n" + CLEAN
        run = Run("h", "reporting", 0, output)
        self.assertIsNone(memcheck.reporting_failure(run))
        self.assertEqual(["a", "b"], memcheck.probes(output, "skipped"))

    def test_reporting_pass_rejects_sanitizer_errors(self) -> None:
        run = Run("h", "reporting", 99, "========= ERROR SUMMARY: 2 errors\n")
        self.assertIn("2 sanitizer errors", memcheck.reporting_failure(run))

    def test_reporting_pass_rejects_missing_summary(self) -> None:
        run = Run("h", "reporting", 0, "PASS\n")
        self.assertIn("no Compute Sanitizer error summary", memcheck.reporting_failure(run))

    def test_both_passes_reject_duplicate_summaries(self) -> None:
        output = "CUDA API-error probe run: a\n" + CLEAN + CLEAN
        reporting = memcheck.reporting_failure(Run("h", "reporting", 0, CLEAN + CLEAN))
        probes = memcheck.probe_failure(Run("h", "probes", 0, output), ["a"])
        self.assertIn("no Compute Sanitizer error summary", reporting)
        self.assertIn("no Compute Sanitizer error summary", probes)

    def test_reporting_pass_rejects_a_probe_that_ran(self) -> None:
        run = Run("h", "reporting", 0, "CUDA API-error probe run: a\n" + CLEAN)
        self.assertIn("ran API-error probes", memcheck.reporting_failure(run))

    def test_reporting_pass_leaves_unavailable_device_to_the_caller(self) -> None:
        self.assertIsNone(memcheck.reporting_failure(Run("h", "reporting", 77, "UNTESTED: no CUDA device\n")))

    def test_probe_pass_accepts_the_skipped_probes(self) -> None:
        output = "CUDA API-error probe run: a\nCUDA API-error probe run: a\n" + CLEAN
        self.assertIsNone(memcheck.probe_failure(Run("h", "probes", 0, output), ["a", "a"]))

    def test_probe_pass_rejects_a_different_probe_set(self) -> None:
        output = "CUDA API-error probe run: a\nCUDA API-error probe run: c\n" + CLEAN
        failure = memcheck.probe_failure(Run("h", "probes", 0, output), ["a", "b"])
        self.assertIn("missing ['b'], extra ['c']", failure)

    def test_probe_pass_compares_probe_multiplicity(self) -> None:
        once = "CUDA API-error probe run: a\n" + CLEAN
        twice = "CUDA API-error probe run: a\nCUDA API-error probe run: a\n" + CLEAN
        fewer = memcheck.probe_failure(Run("h", "probes", 0, once), ["a", "a"])
        more = memcheck.probe_failure(Run("h", "probes", 0, twice), ["a"])
        self.assertIn("missing ['a'], extra []", fewer)
        self.assertIn("missing [], extra ['a']", more)

    def test_probe_pass_rejects_memory_errors(self) -> None:
        output = "CUDA API-error probe run: a\n========= ERROR SUMMARY: 1 error\n"
        self.assertIn("1 sanitizer errors", memcheck.probe_failure(Run("h", "probes", 99, output), ["a"]))

    def test_probe_pass_rejects_failed_probe(self) -> None:
        output = "CUDA API-error probe run: a\n" + CLEAN
        self.assertIn("exit 5", memcheck.probe_failure(Run("h", "probes", 5, output), ["a"]))


    def test_controls_cover_each_pass(self) -> None:
        cases = {(stage, mode): report for stage, _, mode, report in memcheck.CONTROL_CASES}
        self.assertEqual("api", cases[("reporting", "api-failure")])
        self.assertEqual("none", cases[("probes", "api-failure")])
        for stage in ("reporting", "probes"):
            self.assertEqual("none", cases[(stage, "clean")])
            self.assertEqual("memory", cases[(stage, "memory-violation")])

    def test_control_accepts_the_required_report(self) -> None:
        memory = "========= Invalid __global__ write of size 4 bytes\n========= ERROR SUMMARY: 1 error\n"
        api = "========= Program hit cudaErrorInvalidValue (error 1)\n========= ERROR SUMMARY: 1 error\n"
        self.assertIsNone(memcheck.control_failure(Run("c", "control", 0, CLEAN), "none"))
        self.assertIsNone(memcheck.control_failure(Run("c", "control", 99, memory), "memory"))
        self.assertIsNone(memcheck.control_failure(Run("c", "control", 99, api), "api"))

    def test_control_rejects_an_undetected_violation(self) -> None:
        failure = memcheck.control_failure(Run("c", "control", 0, CLEAN), "memory")
        self.assertIn("deliberate memory error was not reported", failure)
        failure = memcheck.control_failure(Run("c", "control", 0, CLEAN), "api")
        self.assertIn("deliberate api error was not reported", failure)

    def test_control_rejects_the_wrong_report(self) -> None:
        api = "========= Program hit cudaErrorInvalidValue (error 1)\n========= ERROR SUMMARY: 1 error\n"
        both = "========= Invalid __global__ write of size 4 bytes\n" + api
        self.assertIsNotNone(memcheck.control_failure(Run("c", "control", 99, api), "memory"))
        self.assertIsNotNone(memcheck.control_failure(Run("c", "control", 99, both), "api"))
        self.assertIsNotNone(memcheck.control_failure(Run("c", "control", 99, api), "none"))

    def test_control_rejects_missing_summary_and_wrong_exit(self) -> None:
        memory = "========= Invalid __global__ write of size 4 bytes\n========= ERROR SUMMARY: 1 error\n"
        self.assertIn("no Compute Sanitizer error summary",
                      memcheck.control_failure(Run("c", "control", 0, "PASS\n"), "none"))
        self.assertIsNotNone(memcheck.control_failure(Run("c", "control", 0, memory), "memory"))
        self.assertIsNotNone(memcheck.control_failure(Run("c", "control", 1, CLEAN), "none"))

    def test_lane_passes_when_every_control_is_decided_as_required(self) -> None:
        status, output = run_lane({})
        self.assertEqual(0, status)
        self.assertIn("MEMCHECK RESULT: PASSED", output)

    def test_lane_fails_on_a_wrongly_decided_control(self) -> None:
        cases = {
            "undetected api error": {("api-failure", "reporting"): (0, CLEAN)},
            "error in the clean control": {("clean", "probes"): (99, MEMORY)},
        }
        for name, control_runs in cases.items():
            with self.subTest(name):
                status, output = run_lane(control_runs)
                self.assertEqual(1, status)
                self.assertIn("MEMCHECK FAILURE: control", output)
                self.assertIn("MEMCHECK RESULT: FAILED", output)

    def test_controls_are_built_by_the_gpu_runner(self) -> None:
        runner = (ROOT / "tools/test-gpu.sh").read_text(encoding="utf-8")
        self.assertIn(f'-o "$build_dir/{memcheck.CONTROLS}"', runner)

if __name__ == "__main__":
    unittest.main()
