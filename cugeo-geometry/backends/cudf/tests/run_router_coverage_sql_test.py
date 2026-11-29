#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Router coverage of the Rust and SQL query tier.

    run_router_coverage_sql_test.py --root ROOT --library IMAGE BINARY::TEST...

Runs each named ``#[ignore]`` live test of the cugeo-geometry-execution crate (the
test binary BINARY, the test TEST) in its own ``cargo test`` process, with
CUGEO_GEOMETRY_CUDF_LIBRARY set to IMAGE, the router coverage image
(tests/support/router_coverage_image.cpp), and CUGEO_GEOMETRY_CUDF_ROUTER_COVERAGE_REPORT
set to a file of that test's. The test keeps its own oracle comparisons.

Prints each test's routed, unrouted-in-call and unrouted-outside-call
allocation counts and bytes, summed over its processes, and their totals.
Exits 1 when a test fails or does not run exactly once, when one of its
processes reports an unrouted allocation on a thread inside a call or the
router not current at exit, or when its processes report no routed
allocation.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CLASSES = ("routed", "unrouted_in_call", "unrouted_outside_call")
LINE = re.compile(
    r"routed (\d+) (\d+) unrouted_in_call (\d+) (\d+) "
    r"unrouted_outside_call (\d+) (\d+) router_current ([01])"
)
PASSED_ONCE = re.compile(r"^test result: ok\. 1 passed; 0 failed;", re.MULTILINE)


def selection(text: str) -> tuple[str, str]:
    binary, separator, test = text.partition("::")
    if not separator or not binary or not test:
        raise argparse.ArgumentTypeError(f"expected BINARY::TEST, got {text!r}")
    return binary, test


def parse_report(path: Path) -> tuple[dict[str, list[int]], list[str]]:
    """The summed counts of a test's report and its failures."""
    totals = {name: [0, 0] for name in CLASSES}
    failures = []
    lines = path.read_text().splitlines() if path.exists() else []
    if not lines:
        failures.append("no process reported a counted allocation")
    for line in lines:
        match = LINE.fullmatch(line.strip())
        if match is None:
            failures.append(f"unrecognized report line {line!r}")
            continue
        values = [int(value) for value in match.groups()]
        for index, name in enumerate(CLASSES):
            totals[name][0] += values[2 * index]
            totals[name][1] += values[2 * index + 1]
        if values[6] != 1:
            failures.append("the router was not the current device resource at exit")
    if totals["unrouted_in_call"][0]:
        allocations, size = totals["unrouted_in_call"]
        failures.append(
            f"{allocations} allocations ({size} bytes) passed the router unrouted "
            "on a thread inside a call"
        )
    if lines and totals["routed"][0] == 0:
        failures.append("no allocation was routed")
    return totals, failures


def describe(totals: dict[str, list[int]]) -> str:
    return " ".join(f"{name} {totals[name][0]}/{totals[name][1]}" for name in CLASSES)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("tests", type=selection, nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    library = args.library.resolve()
    if not library.is_file():
        print(f"router coverage image is missing: {library}", file=sys.stderr)
        return 1
    cargo = shutil.which("cargo")
    if cargo is None:
        print("cargo is required for the router coverage of the SQL tier", file=sys.stderr)
        return 1

    environment = os.environ.copy()
    environment["CUGEO_GEOMETRY_CUDF_LIBRARY"] = str(library)
    environment.pop("CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST", None)
    if not environment.get("BINDGEN_EXTRA_CLANG_ARGS"):
        include = subprocess.check_output(["cc", "-print-file-name=include"], text=True).strip()
        environment["BINDGEN_EXTRA_CLANG_ARGS"] = f"-isystem {include}"
    base = [cargo, "test", "-p", "cugeo-geometry-execution", "--features", "cudf-request"]
    binaries = sorted({binary for binary, _ in args.tests})
    build = subprocess.run(
        [*base, "--no-run", *(item for binary in binaries for item in ("--test", binary))],
        cwd=root, env=environment, check=False,
    )
    if build.returncode != 0:
        print("building the selected test binaries failed", file=sys.stderr)
        return 1

    failed = []
    grand = {name: [0, 0] for name in CLASSES}
    with tempfile.TemporaryDirectory(prefix="router-coverage-") as directory:
        for index, (binary, test) in enumerate(args.tests):
            label = f"{binary}::{test}"
            report = Path(directory) / f"{index}.txt"
            test_environment = environment | {"CUGEO_GEOMETRY_CUDF_ROUTER_COVERAGE_REPORT": str(report)}
            completed = subprocess.run(
                [*base, "--test", binary, test, "--", "--exact", "--include-ignored",
                 "--nocapture"],
                cwd=root, env=test_environment, check=False, capture_output=True, text=True,
            )
            print(completed.stdout, end="")
            print(completed.stderr, end="", file=sys.stderr)
            totals, failures = parse_report(report)
            if completed.returncode != 0:
                failures.insert(0, f"cargo test exited {completed.returncode}")
            elif PASSED_ONCE.search(completed.stdout) is None:
                failures.insert(0, "the test did not run and pass exactly once")
            for name in CLASSES:
                grand[name][0] += totals[name][0]
                grand[name][1] += totals[name][1]
            print(f"[router coverage] {label}: {describe(totals)}", flush=True)
            for failure in failures:
                print(f"FAIL {label}: {failure}", flush=True)
            if failures:
                failed.append(label)
    print(f"router coverage of {len(args.tests)} SQL tests (allocations/bytes): {describe(grand)}")
    if failed:
        print(f"router coverage failed for {len(failed)} tests: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
