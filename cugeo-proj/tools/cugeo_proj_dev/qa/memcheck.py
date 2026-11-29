#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the GPU harnesses under Compute Sanitizer memcheck.

The lane runs in two passes. The reporting pass runs every harness with
CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES=skip and the sanitizer's default CUDA
API-error reporting, so any API error fails it. The probe pass reruns each
harness that skipped probes with its probes enabled and
`--report-api-errors no`, so memcheck still checks the memory accesses of the
deliberate API-error paths. The probe pass must run exactly the probes the
reporting pass skipped.

Before the harnesses, the lane runs the deliberate-violation controls of
tests/sanitizer_controls.cu with the options of each pass. A clean CUDA program
must report nothing; a kernel write past its allocation must be reported in
both passes; a CUDA API error outside any probe must be reported in the
reporting pass and not in the probe pass. A control decided otherwise fails the
lane.

Exit status: 0 every pass passed, 1 a pass failed or its output was not
recognized, 77 a harness found no usable CUDA device and nothing failed.
"""

from __future__ import annotations

import argparse
import collections
import json
import shlex
import os
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Sequence

from ..paths import ROOT

HARNESSES = (
    "cugeo_proj_convergence_gpu_tests",
    "cugeo_proj_utm_numerics",
    "cugeo_proj_utm_domain",
    "cugeo_proj_gpu_tests",
    "cugeo_proj_cylindrical_gpu_tests",
    "cugeo_proj_specialized_gpu_tests",
    "cugeo_proj_projection_surface_gpu_tests",
    "cugeo_proj_equal_area_regressions_gpu_tests",
    "cugeo_proj_world_regressions_gpu_tests",
    "cugeo_proj_azimuthal_repair_regressions_gpu_tests",
    "cugeo_proj_arrow_gpu_tests",
    "cugeo_proj_helmert_gpu_tests",
    "cugeo_proj_frame_gpu_tests",
    "cugeo_proj_geocentric_gpu_tests",
    "cugeo_proj_route_gpu_tests",
    "cugeo_proj_failure_causes_gpu_tests",
    "cugeo_proj_device_resource_gpu_tests",
    "cugeo_proj_cpp_route_gpu_tests",
    "cugeo_proj_cpp_device_resource_gpu_tests",
)
CONTROLS = "cugeo_proj_sanitizer_controls"
REPORTING_OPTIONS: tuple[str, ...] = ()
PROBE_OPTIONS = ("--report-api-errors", "no")
# (pass, options, control mode, the report memcheck must make: none, memory or api)
CONTROL_CASES = (
    ("reporting", REPORTING_OPTIONS, "clean", "none"),
    ("reporting", REPORTING_OPTIONS, "memory-violation", "memory"),
    ("reporting", REPORTING_OPTIONS, "api-failure", "api"),
    ("probes", PROBE_OPTIONS, "clean", "none"),
    ("probes", PROBE_OPTIONS, "memory-violation", "memory"),
    ("probes", PROBE_OPTIONS, "api-failure", "none"),
)
PROBE_SELECTION = "CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES"
SANITIZER_FAILURE = 99
UNAVAILABLE = 77
_PROBE = re.compile(r"^CUDA API-error probe (run|skipped): (.+)$", re.MULTILINE)
_SUMMARY = re.compile(r"^========= ERROR SUMMARY: (\d+) errors?$", re.MULTILINE)
_MEMORY_REPORT = re.compile(r"^========= Invalid ", re.MULTILINE)
_API_REPORT = re.compile(r"^========= Program hit ", re.MULTILINE)


@dataclass
class Run:
    harness: str
    stage: str
    exit_code: int
    output: str


def probes(output: str, state: str) -> list[str]:
    """Sorted names of the probes `output` reports in `state` (`run` or `skipped`)."""
    return sorted(name for found, name in _PROBE.findall(output) if found == state)


def sanitizer_errors(output: str) -> int | None:
    """The error count of the sanitizer summary in `output`, or None without exactly one summary."""
    summaries = _SUMMARY.findall(output)
    return int(summaries[0]) if len(summaries) == 1 else None


def reporting_failure(run: Run) -> str | None:
    """Why a reporting-pass run failed, or None when it passed or found no device."""
    if run.exit_code == UNAVAILABLE:
        return None
    errors = sanitizer_errors(run.output)
    if errors is None:
        return "no Compute Sanitizer error summary"
    if run.exit_code != 0 or errors:
        return f"exit {run.exit_code}, {errors} sanitizer errors"
    if probes(run.output, "run"):
        return f"ran API-error probes with {PROBE_SELECTION}=skip"
    return None


def probe_failure(run: Run, skipped: Sequence[str]) -> str | None:
    """Why a probe-pass run failed, or None when it passed and ran exactly `skipped`."""
    errors = sanitizer_errors(run.output)
    if errors is None:
        return "no Compute Sanitizer error summary"
    if run.exit_code != 0 or errors:
        return f"exit {run.exit_code}, {errors} sanitizer errors"
    ran = probes(run.output, "run")
    if ran != sorted(skipped) or probes(run.output, "skipped"):
        missing = collections.Counter(skipped) - collections.Counter(ran)
        extra = collections.Counter(ran) - collections.Counter(skipped)
        return f"probe set differs from the reporting pass: missing {sorted(missing.elements())}, extra {sorted(extra.elements())}"
    return None


def control_failure(run: Run, report: str) -> str | None:
    """Why memcheck did not decide a control as `report` (none, memory or api) requires, or None."""
    errors = sanitizer_errors(run.output)
    if errors is None:
        return "no Compute Sanitizer error summary"
    memory = len(_MEMORY_REPORT.findall(run.output))
    api = len(_API_REPORT.findall(run.output))
    found = f"exit {run.exit_code}, {errors} sanitizer errors, {memory} memory and {api} API reports"
    if report == "none":
        return None if run.exit_code == 0 and not errors and not memory and not api else found
    detected = memory if report == "memory" else (api and not memory)
    if run.exit_code != SANITIZER_FAILURE or not errors or not detected:
        return f"the deliberate {report} error was not reported alone: {found}"
    return None


def _run(sanitizer: str, binary: pathlib.Path, stage: str, options: Sequence[str], selection: str,
         arguments: Sequence[str] = (), logs: pathlib.Path | None = None) -> Run:
    env = dict(os.environ)
    env[PROBE_SELECTION] = selection
    command = [sanitizer, "--tool", "memcheck", *options, "--error-exitcode", str(SANITIZER_FAILURE),
               str(binary), *arguments]
    print(f"MEMCHECK {stage}: {shlex.join(command)}", flush=True)
    completed = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(completed.stdout)
    if logs is not None:
        logs.mkdir(parents=True, exist_ok=True)
        name = f"{binary.name}-{stage.replace(' ', '-')}"
        (logs / f"{name}.log").write_text(completed.stdout)
        (logs / f"{name}.json").write_text(json.dumps({"argv": command, "exit": completed.returncode}) + "\n")
    return Run(binary.name, stage, completed.returncode, completed.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=pathlib.Path, default=ROOT / "target" / "debug",
                        help="directory holding the harness binaries tools/test-gpu.sh builds")
    parser.add_argument("--sanitizer", default="/usr/local/cuda/bin/compute-sanitizer")
    parser.add_argument("--logs", type=pathlib.Path)
    parser.add_argument("--harness", action="append", choices=HARNESSES,
                        help="run only this harness; repeat for more (default: every harness)")
    args = parser.parse_args(argv)

    failures: list[str] = []
    unavailable = False
    summary = []

    def record(run, failure):
        summary.append({"harness": run.harness, "stage": run.stage, "exit": run.exit_code,
            "status": "skipped" if run.exit_code == UNAVAILABLE else "failed" if failure else "passed",
            "reason": "CUDA device unavailable" if run.exit_code == UNAVAILABLE else failure or ""})
        if args.logs is not None:
            args.logs.mkdir(parents=True, exist_ok=True)
            (args.logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    controls = args.build_dir / CONTROLS
    if not controls.is_file():
        failures.append(f"controls: missing binary {controls}")
    else:
        for stage, options, mode, report in CONTROL_CASES:
            run = _run(args.sanitizer, controls, f"control {mode} {stage}", options, "skip", [mode], args.logs)
            if run.exit_code == UNAVAILABLE:
                record(run, None)
                unavailable = True
                break
            failure = control_failure(run, report)
            record(run, failure)
            if failure:
                failures.append(f"control {mode} with {stage}-pass options: {failure}")
    for harness in args.harness or HARNESSES:
        binary = args.build_dir / harness
        if not binary.is_file():
            failures.append(f"{harness}: missing binary {binary}")
            continue
        reporting = _run(args.sanitizer, binary, "reporting", REPORTING_OPTIONS, "skip", logs=args.logs)
        if reporting.exit_code == UNAVAILABLE:
            record(reporting, None)
            unavailable = True
            continue
        failure = reporting_failure(reporting)
        record(reporting, failure)
        if failure:
            failures.append(f"{harness} reporting pass: {failure}")
            continue
        skipped = probes(reporting.output, "skipped")
        if not skipped:
            continue
        probe = _run(args.sanitizer, binary, "probes", PROBE_OPTIONS, "run", logs=args.logs)
        failure = probe_failure(probe, skipped)
        record(probe, failure)
        if failure:
            failures.append(f"{harness} probe pass: {failure}")

    for failure in failures:
        print(f"MEMCHECK FAILURE: {failure}")
    if failures:
        print("MEMCHECK RESULT: FAILED")
        return 1
    if unavailable:
        print("MEMCHECK RESULT: UNTESTED")
        return UNAVAILABLE
    print("MEMCHECK RESULT: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
