# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tests a suite's build lists, as test ID -> tier, with the IDs and tiers its run record gives (``records``):
``listed_tests``. No test runs.

- ctest: the registrations and ``tier:`` labels of the tests a suite's ``Suite.select`` picks out of its tree, the
  selection the gate's run applies (``ctest.listing``).
- cargo: the tests ``--list`` prints of each test binary the compiler-artifact messages of the run's
  ``cargo-test.log`` name, run in its package directory as cargo runs it; tier merge, but None (``tables.NOT_RUN``
  in a listing file) for those ``--list --ignored`` prints, which cargo-test runs and records none of.
- live: the ``label<TAB>tier`` lines ``tools/live_tests.py`` wrote to ``live/listing.tsv`` before its run.
- unittest: the tests and ``tier`` decorators of its sources (``sources.unittest_tests``).

Unreadable when a listing cannot be read, prints a line it does not recognize or gives a test twice.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import tiers
from membership.ctest import listing, tier_labels
from membership.records import test_artifacts
from membership.sources import unittest_tests
from membership.tables import Suite, Unreadable, clean

def listed_tests(root: Path, build: Path, logs: Path, suite: Suite,
                 problems: list[str]) -> tuple[dict[str, str | None], list[dict]]:
    """The tests of `suite` its build lists, and for a ctest suite the ``ctest.listing`` entries; a ctest entry
    without exactly one known tier label goes to `problems` with tier None."""
    if suite.kind == "ctest":
        tests = listing(root, suite, build / suite.tree, suite.select)
        found: dict[str, str | None] = {}
        for test in tests:
            labels = tier_labels(test)
            if len(labels) != 1 or labels[0] not in tiers.TIERS:
                problems.append(f"{suite.name}: {test['name']}: tier labels {labels}, expected exactly one of "
                                f"{', '.join(tiers.TIERS)}")
            found[test["name"]] = labels[0] if len(labels) == 1 and labels[0] in tiers.TIERS else None
        return found, tests
    if suite.kind == "cargo":
        return cargo_tests(root, logs / "cargo-test.log"), []
    if suite.kind == "live":
        return live_tests(logs / "live/listing.tsv"), []
    return dict(unittest_tests(root, suite)), []


def cargo_tests(root: Path, log: Path) -> dict[str, str | None]:
    if not log.is_file():
        raise Unreadable(f"missing {log}")
    found: dict[str, str | None] = {}
    for prefix, executable, package in test_artifacts(root, log.read_text(errors="replace").splitlines()):
        ignored = set(terse(executable, package, ("--ignored",)))
        for name in terse(executable, package, ()):
            test = f"{prefix}::{name}"
            if test in found:
                raise Unreadable(f"cargo-test: two test binaries list {test}")
            found[test] = None if name in ignored else "merge"
    return found


def terse(executable: Path, package: Path, options: tuple[str, ...]) -> list[str]:
    """The test names ``<executable> --list --format terse`` with `options` prints, run in its package directory
    as cargo runs it."""
    listed = subprocess.run([str(executable), "--list", "--format", "terse", *options], cwd=package,
                            capture_output=True, text=True, check=False)
    if listed.returncode != 0:
        raise Unreadable(f"cargo-test: {executable} --list exited {listed.returncode}: {clean(listed.stderr)[-300:]}")
    names = []
    for line in listed.stdout.splitlines():
        if line.endswith(": test"):
            names.append(line.removesuffix(": test"))
        elif not line.endswith(": bench"):
            raise Unreadable(f"cargo-test: {executable} --list printed a line that names no test: {line!r}")
    return names


def live_tests(path: Path) -> dict[str, str | None]:
    if not path.is_file():
        raise Unreadable(f"missing {path}")
    found: dict[str, str | None] = {}
    for line in path.read_text().splitlines():
        label, tab, tier = line.partition("\t")
        if not tab or not label or tier not in tiers.TIERS:
            raise Unreadable(f"{path}: a line that is no label and tier: {line!r}")
        if label in found:
            raise Unreadable(f"{path} lists {label} twice")
        found[label] = tier
    return found
