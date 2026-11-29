# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run records of the ctest, cargo and live suites.

``ctest_record`` reads a ctest JUnit file, ``cargo_record`` a ``cargo test`` log written with
``--message-format=json-render-diagnostics``, ``live_record`` a live-test ``summary.json``; each returns the
observed tests by ID and is Unreadable on a missing file and on a test ID given twice. ``ctest_record`` reads a
skipped test's output for the waiver lines ``WAIVED`` matches. ``ctest_record`` and
``live_record`` are also Unreadable on an unknown status, ``live_record`` on a summary that is not a list of
entries that each name a test. ``cargo_record`` is also Unreadable on a ``Running`` line whose binary has no
compiler-artifact message and on a package outside the checkout. It recognizes results preceded by stray text and
statuses on the following line; another status matches nothing, so its test is absent from the record. A cargo test
ID is ``<package dir>/<kind>/<target>::<test>``, the package directory relative to the checkout.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from membership.tables import Observed, Unreadable, clean

CTEST_STATUSES = {"run": True, "fail": True, "notrun": False, "disabled": False}
# run_compute_sanitizer.sh prints the waiver line when the entry matches the defect.
WAIVED = re.compile(r"^SANITIZER EXTERNAL DEFECT WAIVED: ([a-z0-9][a-z0-9.-]*):", re.M)
LIVE_STATUSES = {"PASS": True, "FAIL": True, "SKIP": False}
# The ctest label that exempts a merge-tier entry from the 90 s limit of test_membership.py check.
BUDGET_EXEMPT = "budget:exempt"


def ctest_record(path: Path) -> dict[str, Observed]:
    if not path.is_file():
        raise Unreadable(f"missing {path}")
    observed = {}
    for case in ElementTree.parse(path).getroot().iter("testcase"):
        labels = ""
        for prop in case.iter("property"):
            if prop.get("name") == "cmake_labels":
                labels = prop.get("value", "")
        tier_labels = [label.removeprefix("tier:") for label in labels.split(";") if label.startswith("tier:")]
        status = case.get("status", "")
        if status not in CTEST_STATUSES:
            raise Unreadable(f"{path}: {case.get('name', '')}: unknown status {status!r}")
        try:
            seconds = float(case.get("time", ""))
        except ValueError:
            seconds = math.nan
        if not 0 <= seconds < math.inf:
            raise Unreadable(f"{path}: {case.get('name', '')}: time {case.get('time')!r} is no duration")
        skipped = case.find("skipped")
        name = case.get("name", "")
        if name in observed:
            raise Unreadable(f"{path}: the test {name!r} has two results")
        observed[name] = Observed(
            tier_labels[0] if len(tier_labels) == 1 else None,
            CTEST_STATUSES[status],
            clean(skipped.get("message", "") if skipped is not None else status),
            status == "run",
            tuple(WAIVED.findall(case.findtext("system-out") or "")) if skipped is not None else (),
            seconds,
            BUDGET_EXEMPT in labels.split(";"),
        )
    return observed


RUNNING = re.compile(r"^\s*Running (?:unittests )?\S+ \((\S+)\)\s*$")
RESULT = re.compile(r"test (\S+)(?: - should panic\b.*?)? \.\.\.\s+(ok|FAILED|ignored)(?:, (.*))?$")


def test_artifacts(root: Path, lines) -> list[tuple[str, Path, Path]]:
    """``(<package dir>/<kind>/<target>, executable, package directory)`` of each test executable cargo's
    compiler-artifact messages among `lines` name; Unreadable when a package lies outside the checkout `root`."""
    found = []
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except ValueError:  # fail-open-ok: a test's own output may start with a brace; artifacts are whole lines
            continue
        if message.get("reason") == "compiler-artifact" and message.get("executable") and message["profile"]["test"]:
            package = Path(message["manifest_path"]).parent.resolve()
            if not package.is_relative_to(root.resolve()):
                raise Unreadable(f"cargo built the package {package}, outside the checkout {root}")
            package_name = package.relative_to(root.resolve()).as_posix()
            target = message["target"]
            found.append((f"{package_name}/{target['kind'][0]}/{target['name']}", Path(message["executable"]), package))
    return found


def cargo_prefixes(root: Path, lines) -> dict[str, str]:
    """Executable file name -> ``<package dir>/<kind>/<target>``, from cargo's compiler-artifact messages;
    Unreadable when a package lies outside the checkout `root`."""
    return {executable.name: prefix for prefix, executable, _ in test_artifacts(root, lines)}


def cargo_record(root: Path, path: Path) -> dict[str, Observed]:
    if not path.is_file():
        raise Unreadable(f"missing {path}")
    lines = path.read_text(errors="replace").splitlines()
    prefixes = cargo_prefixes(root, lines)
    observed, prefix = {}, None
    for index, line in enumerate(lines):
        running = RUNNING.match(line)
        if running:
            name = Path(running.group(1)).name
            if name not in prefixes:
                raise Unreadable(f"{path}: no compiler-artifact message for {running.group(1)}; run cargo test "
                                 "with --message-format=json-render-diagnostics")
            prefix = prefixes[name]
            continue
        result = RESULT.search(line)
        if not result and index + 1 < len(lines) and re.fullmatch(r"\s*(?:ok|FAILED|ignored)(?:, .*)?", lines[index + 1]):
            result = RESULT.search(line + "\n" + lines[index + 1])
        if result and prefix is not None:
            key = f"{prefix}::{result.group(1)}"
            if key in observed:
                raise Unreadable(f"{path}: duplicate result lines for test ID {key}")
            observed[key] = Observed("merge", result.group(2) != "ignored", clean(result.group(3) or result.group(2)),
                                     result.group(2) == "ok")
    return observed


def live_record(path: Path) -> dict[str, Observed]:
    if not path.is_file():
        raise Unreadable(f"missing {path}")
    observed = {}
    entries = json.loads(path.read_text())
    if not isinstance(entries, list) or not all(isinstance(entry, dict) and entry.get("test") for entry in entries):
        raise Unreadable(f"{path}: expected a list of entries that each name a test")
    for entry in entries:
        if entry.get("status") not in LIVE_STATUSES:
            raise Unreadable(f"{path}: {entry.get('test')}: unknown status {entry.get('status')!r}")
        if entry["test"] in observed:
            raise Unreadable(f"{path}: the test {entry['test']!r} has two entries")
        observed[entry["test"]] = Observed(entry.get("tier"), LIVE_STATUSES[entry["status"]],
                                           clean(entry.get("detail", "")), entry["status"] == "PASS")
    return observed
