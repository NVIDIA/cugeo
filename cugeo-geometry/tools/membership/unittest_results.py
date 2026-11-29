# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect unittest callback outcomes by test ID for a checkout's membership record."""

from __future__ import annotations

import re
import sys
import time
import unittest
from pathlib import Path

import tiers
from membership.tables import clean, relative_file

SETUP = re.compile(r"setUp(?:Module|Class) \((.+)\)")


def test_tier(test: unittest.TestCase) -> str:
    method = getattr(test, getattr(test, "_testMethodName", ""), None)
    return getattr(method, tiers.ATTRIBUTE, None) or getattr(type(test), tiers.ATTRIBUTE, None) or "merge"


def test_exempt(test: unittest.TestCase) -> bool:
    method = getattr(test, getattr(test, "_testMethodName", ""), None)
    return bool(getattr(method, tiers.EXEMPT_ATTRIBUTE, None) or getattr(type(test), tiers.EXEMPT_ATTRIBUTE, None))


def module_file(root: Path, module) -> str | None:
    return relative_file(root, getattr(module, "__file__", None) or "")


def test_file(root: Path, test: unittest.TestCase) -> str | None:
    return module_file(root, sys.modules.get(type(test).__module__))


def module_line(file: str, tests: int, seconds: float) -> str:
    return f"MODULE {file} {tests} tests {seconds:.1f} s"


def empty_module_lines(root: Path, modules, ran: set[str]) -> list[str]:
    """The `0 tests` lines of the files of `modules`, in load order, that are not in `ran`."""
    files = dict.fromkeys(module_file(root, module) for module in modules)
    return [module_line(file, 0, 0.0) for file in files if file and file not in ran]


def setup_file(root: Path, description: str) -> str | None:
    """The file of the module that a test id `setUpModule (m)` or `setUpClass (m.Class)` names."""
    named = SETUP.fullmatch(description)
    parts = named[1].split(".") if named else []
    return next((module_file(root, sys.modules[".".join(parts[:k])])
                 for k in range(len(parts), 0, -1) if ".".join(parts[:k]) in sys.modules), None)


class RecordingResult(unittest.TextTestResult):
    """Record each unittest outcome as tier, outcome, detail and checkout-relative source file, and write to the
    stream a `MODULE <file> <tests> tests <seconds> s` line per contiguous run of a test file (a file that runs
    again gets another line), per setUpModule or setUpClass error or skip, and per loaded file in `modules`
    that ran no test; the seconds are the sum of the file's tests' durations, so fixtures are not attributed. A file's
    line is written before the next file's first test starts, not before its setUpModule. `timing` holds each
    test's startTest-to-stopTest seconds and whether it declares ``budget_exempt``, by test ID."""

    def __init__(self, stream, descriptions, verbosity, *, root: Path, modules=()):
        super().__init__(stream, descriptions, verbosity)
        self.root, self.modules = root, modules
        self.outcomes: dict[str, tuple[str, str, str, str | None]] = {}
        self.run: list | None = None
        self.began = 0.0
        self.timing: dict[str, tuple[float, bool]] = {}
        self.seen: set[str] = set()

    def write_line(self, file: str | None, tests: int, seconds: float) -> None:
        if file is not None:
            self.seen.add(file)
            self.stream.writeln("\n" + module_line(file, tests, seconds))
            self.stream.flush()

    def end_run(self) -> None:
        if self.run is not None:
            self.write_line(*self.run)
            self.run = None

    def startTest(self, test):
        file = test_file(self.root, test)
        if self.run is None or self.run[0] != file:
            self.end_run()
            self.run = [file, 0, 0.0]
        self.run[1] += 1
        self.began = time.monotonic()
        super().startTest(test)

    def stopTest(self, test):
        super().stopTest(test)
        seconds = time.monotonic() - self.began
        self.run[2] += seconds
        self.timing[test.id()] = (seconds, test_exempt(test))

    def stopTestRun(self):
        super().stopTestRun()
        self.end_run()
        for line in empty_module_lines(self.root, self.modules, self.seen):
            self.stream.writeln("\n" + line)
        self.stream.flush()

    def note(self, test, outcome: str, detail: str = "") -> None:
        if not isinstance(test, unittest.TestCase) and SETUP.fullmatch(test.id()):
            self.end_run()
            self.write_line(setup_file(self.root, test.id()), 0, 0.0)
        previous = self.outcomes.get(test.id())
        if previous and previous[1] in ("fail", "error") and outcome == "pass":
            return
        self.outcomes[test.id()] = (test_tier(test), outcome, clean(detail), test_file(self.root, test))

    def addSuccess(self, test):
        super().addSuccess(test)
        self.note(test, "pass")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.note(test, "fail")

    def addError(self, test, err):
        super().addError(test, err)
        self.note(test, "error")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.note(test, "skip", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.note(test, "pass")

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.note(test, "fail")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.note(test, "fail")
        elif test.id() not in self.outcomes:
            self.note(test, "pass")
