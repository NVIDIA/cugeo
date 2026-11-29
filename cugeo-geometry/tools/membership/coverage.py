# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source rules over the tracked files: each test, checker and test-registering CMake file runs in a gate suite or
has an ``unrun.tsv`` reason (``coverage``); each guard has a negative control (``read_controls``) that runs in the
gate (``controls_ran``). Each rule appends its problems to `problems`.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

from membership.tables import CONTROLS_COLUMNS, MEMBERSHIP, UNRUN_COLUMNS, Observed, read_table

# Guards beside check_*.py and validate_*.py that need a negative control.
GUARDS = (
    "tools/abi_mirrors.py",
    "tools/adapter_layers.py",
    "tools/engine_layers.py",
    "tools/fail_open.py",
    "tools/python_floor.py",
    "tools/raster_host_suite.sh",
    "tools/run_all_suites.sh",
    "tools/rust_toolchain.py",
    "tools/test_membership.py",
    "tools/tracker_references.py",
    "tools/upstream_names.py",
)
GUARD_PATTERNS = ("check_*.py", "validate_*.py")
COVERED_PATTERNS = ("test_*.py", "check_*.py", "validate_*.py")
NOT_TESTS = ("tools/test_membership.py",)
ADD_TEST = re.compile(r"^\s*add_test\s*\(", re.M)


def coverable(root: Path, path: str) -> bool:
    """Whether coverage asks a suite to run the tracked file `path`: a ``COVERED_PATTERNS`` script, or a CMake
    file that calls ``add_test``. Fixtures, data and helper scripts are not."""
    base = path.rsplit("/", 1)[-1]
    if path in NOT_TESTS:
        return False
    if any(fnmatch.fnmatch(base, pattern) for pattern in COVERED_PATTERNS):
        return True
    if base == "CMakeLists.txt" or base.endswith(".cmake"):
        return bool(ADD_TEST.search((root / path).read_text(errors="replace")))
    return False


def read_unrun(root: Path, files: list[str], problems: list[str]) -> set[str]:
    """The paths of the unrun.tsv rows; a row without a reason or naming no tracked file is a problem."""
    unrun = set()
    for path, reason in read_table(root / MEMBERSHIP / "unrun.tsv", UNRUN_COLUMNS):
        if not reason.strip():
            problems.append(f"unrun.tsv: {path}: no reason")
        if path not in files:
            problems.append(f"unrun.tsv: {path}: not a tracked file")
        unrun.add(path)
    return unrun


def coverage(root: Path, files: list[str], covered: set[str], unrun: set[str], problems: list[str]) -> None:
    """A problem for each ``coverable`` tracked file that no suite ran (`covered`) and no unrun.tsv row names."""
    for path in sorted({path for path in files if coverable(root, path)} - covered - unrun):
        problems.append(f"{path}: runs in no gate suite and is not in unrun.tsv")


def read_controls(root: Path, files: list[str], suites: set[str], problems: list[str]) -> set[tuple[str, str]]:
    """The ``(suite, test)`` negative controls of negative-controls.tsv. A problem for a guard (``GUARDS``, and each
    tracked ``GUARD_PATTERNS`` file) without a row, a row naming no tracked file, a suite outside `suites`, or a
    waived row (suite ``none``) without a reason in its third column."""
    guards = {path for path in files
              if any(fnmatch.fnmatch(path.rsplit("/", 1)[-1], pattern) for pattern in GUARD_PATTERNS)}
    guards |= set(GUARDS)
    named, controls = set(), set()
    for guard, suite, test in read_table(root / MEMBERSHIP / "negative-controls.tsv", CONTROLS_COLUMNS):
        named.add(guard)
        if guard not in files:
            problems.append(f"negative-controls.tsv: {guard}: not a tracked file")
        if suite == "none":
            if not test.strip():
                problems.append(f"negative-controls.tsv: {guard}: a waived control needs a reason")
        elif suite not in suites:
            problems.append(f"negative-controls.tsv: {guard}: unknown suite {suite}")
        else:
            controls.add((suite, test))
    for guard in sorted(guards - named):
        problems.append(f"{guard}: no negative control in negative-controls.tsv")
    return controls


def controls_ran(controls: set[tuple[str, str]], observed: dict[str, dict[str, Observed]],
                 problems: list[str]) -> None:
    """A problem for each negative control that did not run in the gate: absent from its suite's record or
    skipped."""
    for suite, test in sorted(controls):
        seen = observed.get(suite, {}).get(test)
        if seen is None or not seen.ran:
            state = "did not run" if seen is None else f"skipped ({seen.detail})"
            problems.append(f"negative-controls.tsv: {suite} {test}: the control {state}")
