# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A ctest suite's tree as ``ctest --show-only=json-v1`` lists it: its tests (``listing``), the tier label of each
(``tier_labels``), the checkout files its registrations name (``named_files``) and the cargo tests its runner
commands select (``selections``), with the environment ctest gives a test command. Unreadable on a tree that is
not configured from the gate's source directory in this checkout, a listing ctest cannot give, and a runner
selection that ctest may run or grade otherwise than it is read here.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from membership.tables import Suite, Unreadable, clean, relative_file

# Ctest runners that run #[ignore] tests of one cargo test target by exact name: runner -> that target's test ID
# prefix. A runner command line with ``--list-selectors`` appended prints the tests it runs, one per line.
CTEST_RUNNERS = {
    "backends/cudf/tests/run_rust_public_dso_test.py": "crates/execution/test/cugeo_geometry_cudf_native_parity",
}

# Test properties that leave a ctest command line, its environment and the grading of its result as they are: none
# can make a failing run pass or skip. A run that ``REQUIRED_FILES`` or a failed ``FIXTURES_REQUIRED`` setup stops is
# ``notrun``, which credits no selection, and ``TIMEOUT`` can only fail a run. ``SPATIAL_TEST_TIER`` records the tier
# label backends/cuda/cmake/TestTiers.cmake added, which ctest never reads. ``_CMAKE_TEST_BUILD_DEPENDS``,
# which CMake 4.5 records for a test whose command names a target, selects tests only for ``ctest --out-of-date``,
# which the gate never passes. ``ENVIRONMENT`` is modelled
# (``ctest_environment``) and ``WORKING_DIRECTORY``, which ctest lists for every test, is where the runner runs; any
# other property, such as ``ENVIRONMENT_MODIFICATION``, ``RESOURCE_GROUPS``, ``WILL_FAIL``, the regular expression
# and skip properties, ``TIMEOUT_AFTER_MATCH`` or ``DISABLED``, makes a runner's selection Unreadable.
COMMAND_NEUTRAL_PROPERTIES = frozenset((
    "ATTACHED_FILES", "ATTACHED_FILES_ON_FAIL", "COST", "DEPENDS", "FIXTURES_CLEANUP", "FIXTURES_REQUIRED",
    "FIXTURES_SETUP", "LABELS", "MEASUREMENT", "PROCESSORS", "REQUIRED_FILES", "RESOURCE_LOCK", "RUN_SERIAL",
    "TIMEOUT", "SPATIAL_TEST_TIER", "_CMAKE_TEST_BUILD_DEPENDS", "ENVIRONMENT", "WORKING_DIRECTORY",
))


def cmake_cache(path: Path) -> dict[str, str]:
    """Entry values of a CMakeCache.txt by name."""
    entries = {}
    for line in path.read_text(errors="replace").splitlines():
        found = re.match(r"([^#/][^:=]*):[A-Z]+=(.*)$", line)
        if found:
            entries[found.group(1)] = found.group(2)
    return entries


def gate_cache(root: Path, suite: Suite, tree: Path) -> dict[str, str]:
    """The cache of `tree`; Unreadable unless it is configured from ``root/suite.source``, the source directory
    tools/build_native.sh and tools/run_all_suites.sh configure, so its tests and build are this checkout's."""
    cache = tree / "CMakeCache.txt"
    if not cache.is_file():
        build = f"; build it with {suite.recipe}" if suite.recipe else ""
        raise Unreadable(f"{suite.name}: {tree} is not a configured tree{build}")
    entries = cmake_cache(cache)
    source = entries.get("CMAKE_HOME_DIRECTORY", "")
    if not source or Path(source).resolve() != (root / suite.source).resolve():
        raise Unreadable(f"{suite.name}: {tree} was configured from {source or 'an unknown source'}; the gate "
                         f"configures {root / suite.source}")
    return entries


def show_only(suite: Suite, tree: Path, options: tuple[str, ...] = ()) -> dict:
    """The ``ctest --show-only=json-v1`` document of `tree`, from the ctest on PATH, which the gate runs, of the
    tests the ctest selection `options` picks (every test when empty); Unreadable when ctest fails or the document
    is not ctestInfo version 1."""
    listed = subprocess.run(["ctest", "--test-dir", str(tree), "--show-only=json-v1", *options],
                            capture_output=True, text=True, check=False)
    if listed.returncode != 0:
        raise Unreadable(f"{suite.name}: ctest --show-only failed in {tree}: {listed.stderr.strip()}")
    data = json.loads(listed.stdout)
    if data.get("kind") != "ctestInfo" or data.get("version", {}).get("major") != 1:
        raise Unreadable(f"{suite.name}: ctest --show-only=json-v1 of {tree} is not ctestInfo version 1")
    return data


def listing(root: Path, suite: Suite, tree: Path, options: tuple[str, ...] = ()) -> list[dict]:
    """The tests of `tree` the ctest selection `options` picks (every test when empty) from ``ctest
    --show-only=json-v1``, each with ``properties`` as a name -> value dict and ``file``, the checkout-relative path
    of the file whose ``add_test`` registered it (None outside the checkout). Unreadable as ``gate_cache`` and
    ``show_only`` state, and when it lists no test or a name twice."""
    gate_cache(root, suite, tree)
    data = show_only(suite, tree, options)
    graph = data.get("backtraceGraph", {})
    tests = []
    for test in data.get("tests", []):
        properties = {item["name"]: item["value"] for item in test.get("properties", [])}
        file = None
        if "backtrace" in test and graph:
            file = relative_file(root, graph["files"][graph["nodes"][test["backtrace"]]["file"]])
        tests.append({**test, "properties": properties, "file": file})
    if not tests:
        raise Unreadable(f"{suite.name}: {tree} registers no test")
    names = [test["name"] for test in tests]
    if len(set(names)) != len(names):
        twice = sorted({name for name in names if names.count(name) > 1})
        raise Unreadable(f"{suite.name}: {tree} registers a test name twice, so one result hides another: {twice}")
    if set(suite.required) - {test["name"] for test in tests}:
        raise Unreadable(f"{suite.name}: native listing lacks required tests {suite.required}")
    return tests


# The script backends/cuda/cmake/ComputeSanitizer.cmake runs every real compute-sanitizer under, by file
# name, and the options of its waiver of an external defect: each takes one value, and ``--`` ends them.
SANITIZER_RUNNER = "run_compute_sanitizer.sh"
WAIVER_OPTIONS = frozenset(("--external-defect", "--exit-status", "--signature"))


def sanitizer_waiver(command: list[str]) -> tuple[dict[str, list[str]], list[str]] | None:
    """For a command ``/bin/sh <dir>/run_compute_sanitizer.sh --external-defect DEFECT ... -- <sanitizer> ...``,
    the waiver's values by option and the command after its ``--``; None for any other command. ValueError on a
    waiver the runner refuses: an unknown option, an option without a non-empty value, a second or missing
    ``--external-defect``, no or a repeated ``--exit-status``, no ``--signature``, or no ``--``."""
    if len(command) < 3 or command[0] != "/bin/sh" or Path(command[1]).name != SANITIZER_RUNNER \
            or command[2] != "--external-defect":
        return None
    values: dict[str, list[str]] = {}
    index = 2
    while index < len(command) and command[index] != "--":
        option = command[index]
        if option not in WAIVER_OPTIONS or index + 1 >= len(command) or not command[index + 1]:
            raise ValueError(f"malformed sanitizer waiver at {option!r}")
        values.setdefault(option, []).append(command[index + 1])
        index += 2
    if index >= len(command):
        raise ValueError("a sanitizer waiver without its closing --")
    statuses = values.get("--exit-status", [])
    if len(values.get("--external-defect", [])) != 1 or not statuses or not values.get("--signature"):
        raise ValueError("a sanitizer waiver needs one --external-defect, an --exit-status and a "
                         "--signature")
    if len(set(statuses)) != len(statuses):
        raise ValueError("a sanitizer waiver repeats an --exit-status")
    return values, command[index + 1:]


def external_defect(suite: str, test: dict) -> str | None:
    """The external defect whose waiver a ``listing`` test's command declares (``sanitizer_waiver``), or None;
    Unreadable on a malformed waiver."""
    try:
        waiver = sanitizer_waiver(test.get("command", []))
    except ValueError as error:
        raise Unreadable(f"{suite}: {test['name']}: {error}") from error
    return waiver[0]["--external-defect"][0] if waiver else None


def tier_labels(test: dict) -> list[str]:
    """The tiers of the ``tier:<tier>`` labels of a ``listing`` test."""
    return [label.removeprefix("tier:") for label in test["properties"].get("LABELS", []) if label.startswith("tier:")]


def named_files(root: Path, test: dict) -> set[str]:
    """Checkout files a ``listing`` test registers: the file of its ``add_test`` and each file its command or the
    value of a ``KEY=value`` argument names by absolute path."""
    found = {test["file"]} if test["file"] else set()
    for argument in test.get("command", [])[1:]:
        found |= {path for value in (argument, argument.split("=", 1)[-1]) if (path := relative_file(root, value))}
    return found


def selections(root: Path, suite: str, tests: list[dict]) -> set[tuple[str, str]]:
    """``(cargo test ID, entry)`` for each cargo test a ``listing`` test runs through a ``CTEST_RUNNERS`` runner
    (``runner_selection``)."""
    return {(test_id, test["name"]) for test in tests for test_id in runner_selection(root, suite, test)}


def ctest_environment(entries: list[str]) -> dict[str, str]:
    """The environment ctest gives a test command whose ``ENVIRONMENT`` elements are `entries`: this process's,
    with ``CTEST_INTERACTIVE_DEBUG_MODE=1``, which ctest 3.28 and 4 set for each test of a ``ctest --test-dir``
    run, then each ``NAME=value`` element set in order (the first ``=`` splits it) and each element without ``=``
    unset."""
    environment = {**os.environ, "CTEST_INTERACTIVE_DEBUG_MODE": "1"}
    for element in entries:
        name, equals, value = element.partition("=")
        if equals:
            environment[name] = value
        else:
            environment.pop(name, None)
    return environment


def runner_selection(root: Path, suite: str, test: dict) -> list[str]:
    """Cargo test IDs the ``listing`` test `test` runs through a ``CTEST_RUNNERS`` runner its command names by
    absolute path; none for another command. The runner runs with ``--list-selectors`` appended, in the test's
    ``WORKING_DIRECTORY`` and with ``ctest_environment``, as ctest runs the command, whose executable the listing
    gives as ctest resolves it. Unreadable when the command names several runners, when the test sets a property
    outside ``COMMAND_NEUTRAL_PROPERTIES``, or when the runner lists no selection."""
    entry, command = test["name"], test.get("command", [])
    runners = {relative_file(root, argument) for argument in command[1:]} & set(CTEST_RUNNERS)
    if not runners:
        return []
    if len(runners) > 1:
        raise Unreadable(f"{suite}: {entry}: names several ctest runners: {sorted(runners)}")
    prefix = CTEST_RUNNERS[runners.pop()]
    properties = test["properties"]
    unmodelled = sorted(set(properties) - COMMAND_NEUTRAL_PROPERTIES)
    if unmodelled:
        raise Unreadable(f"{suite}: {entry}: sets {', '.join(unmodelled)}, which may change how ctest runs or "
                         "grades its runner; only ENVIRONMENT is modelled")
    listed = subprocess.run([*command, "--list-selectors"], cwd=properties.get("WORKING_DIRECTORY"),
                            env=ctest_environment(properties.get("ENVIRONMENT", [])), capture_output=True, text=True,
                            check=False)
    if listed.returncode != 0 or not listed.stdout.strip():
        raise Unreadable(f"{suite}: {entry}: --list-selectors listed nothing (exit {listed.returncode}): "
                         f"{clean(listed.stderr)[-300:]}")
    names = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    if any(not re.fullmatch(r"\w+(::\w+)*", name) for name in names):
        raise Unreadable(f"{suite}: {entry}: --list-selectors printed a line that is no test name: {names[:3]}")
    return [f"{prefix}::{name}" for name in names]
