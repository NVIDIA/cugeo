#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test membership: the gate's per-test check and its unittest runner.

    test_membership.py preflight [--leave-out SUITE]... <build-dir>
    test_membership.py check [--tier T] [--scoped] [--leave-out SUITE]... [--base-listing FILE] [--carried FILE]
                             <build-dir> <log-dir>
    test_membership.py carry [--base-listing FILE] [--carried FILE] <log-dir>
    test_membership.py list
    test_membership.py unittest <suite> <log-dir>

The tests a suite of ``suites()`` must run are the tests its build lists (``membership.listings``), each at the tier
its own source declares: a ctest tree's ``tier:`` label, the ``tier:`` clause of a live test's ignore reason, the
``tier`` decorator of a Python test (``tools/tiers.py``); undeclared is merge. No inventory file enumerates every test a suite must run.

``preflight`` (read-only check; the gate runs it before any suite and stops on a failure) needs no test run. It
fails (exit 1) on:

- a ``unrun.tsv`` row or waived negative control without a reason, a ``unrun.tsv`` row or negative-control guard
  that is no tracked file, a negative control of an unknown suite, and a guard (``check_*.py``,
  ``validate_*.py``, ``coverage.GUARDS``) without a negative-control row;
- a declared skip of a whole-device suite (``Suite.whole_device``), whose every test must execute;
- a line ``tools/fail_open.py`` reports over every tracked file of the repository, the lint the pre-commit hook
  also runs;
- a line ``tools/tracker_references.py`` reports over every tracked file of the repository, every library's
  included: a configured-project issue, merge-request or milestone link, a qualified project tracker reference
  or a bare ``#IID`` reference; and missing, unreadable or unrecognized tracker host/project configuration;
- a line ``tools/upstream_names.py`` reports over every tracked file of the repository outside stored oracle data:
  a name of a reference engine's internals that is not one of the quoted reference messages it allows;
- a prebuilt ctest tree (``Suite.prebuilt``) under ``<build-dir>`` that is not configured from its component
  directory of this checkout with the Ninja generator, that CMake would regenerate, or that ``ninja -n`` of its
  default build and of every build output a test runs or preloads would still rebuild (``build_tree.stale``; the
  symbolic output of a CMake utility target, which runs on every build, is not counted; the Velox bridge's Cargo
  input freshness and propagated always-run dirtiness have an explicit reported temporary waiver, while archive
  existence/mtime and unrelated native work remain checked); a test that runs a
  file under the tree or preloads a library that is no build output of it; a test whose command ctest does not
  find; a test name registered twice; a cugeo-geometry-cudf tree whose configured source-closure guard rejects included
  files, invalid roots, included symlinks or generated identity pins, or whose guard is missing;
- a command form of the ``ctest-cugeo-geometry-cuda`` tree that ``native.native_suite.tree_problems`` refuses.

``check`` (read-only check; the gate's last suite) compares each suite's listing with its run in ``<log-dir>`` and
fails (exit 1) on the preflight table rules and:

- a suite whose listing cannot be read or lists no test, and a run record that is missing, lists no test, gives a
  test twice or holds an unknown status, outcome or tier;
- a listed test whose tier the run selects (``--tier``, default ``CUGEO_TEST_TIER``, else merge) that is not in
  its suite's run record, and a test the run record names that the listing lacks;
- a test whose tier in the run record differs from its listed tier; a test of a tier the run does not select that
  ran; a ``python-qualification`` test at tier ``nightly``, which no job runs (the nightly runs the other
  suites' nightly tiers);
- a test that skipped without a declared skip, unless its tier is one the run does not select;
- a test of a whole-device suite (``Suite.whole_device``) that skipped, whatever the declared skips or a waiver hold;
- a ctest test whose command declares an external defect (``membership.ctest.sanitizer_waiver``,
  backends/cuda/cmake/ComputeSanitizer.cmake) and that skipped without exactly one waiver line, the one of
  that defect, in its output (``membership.records.WAIVED``): the runner prints it only when the entry
  matched the defect in this run. Its declared skips do not apply;
- an ``#[ignore]`` cargo test without a declared skip that no live test ``<target>::<test>`` of the run and no
  ctest entry that ran or whose tier the run does not select selects (``ctest.selections``, through the runner's
  ``--list-selectors``);
- a declared skip of a suite in the run that no test of the suite's listing matches;
- a ctest entry without exactly one tier label;
- a tracked ``test_*.py``, ``check_*.py``, ``validate_*.py`` or CMake file that calls ``add_test`` that no suite ran
  (unittest records, the ``add_test`` file and the files a ctest command names) and no ``unrun.tsv`` row names,
  except with ``--scoped``;
- a negative control that did not run in the gate.

It prints ``SKIP <suite>: <test>: <detail> (waived: <reason>)`` for each test that skipped under a declared skip
or a confirmed external-defect waiver.

Time is reported, never failed: in a merge run it prints ``SLOW <suite>: <test>: <seconds> s`` for each merge-tier
ctest entry or unittest test over 60 s (``BUDGET_SECONDS``; a ctest entry's ``time`` in its JUnit case, a unittest
test's ``seconds`` in its record row, its startTest-to-stopTest time), slowest first, exempt or not, and
``OVER <suite>: <test>: <seconds> s`` for each such entry over 90 s (``BUDGET_FLAG_SECONDS``) that is not exempt: a
ctest registration without the label ``budget:exempt``, a unittest test without ``@tier("merge", budget_exempt=
"<reason>")``. Neither line fails the check: run-to-run variance on one host exceeds 1.5x, so a time limit would fail
sound changes. A ``FAIL`` line per problem follows.

It writes the commit's test listing, ``suite<TAB>test<TAB>tier`` with tier ``-`` for an ``#[ignore]`` cargo test,
to ``<log-dir>/test-listing.tsv``: each suite it listed; then, of each other suite, the rows of ``--carried FILE``,
the listing of the suites whose passes another pipeline of this commit's tree proved; then, of each suite still
absent, the rows of ``--base-listing FILE``, the listing of the base commit, which a suite the run left out of its
scope has unchanged. The compared suites are those it listed and those FILE of ``--carried`` lists. For each, it
prints ``REMOVED <suite>: <test>`` for each test the base listing holds that the commit's listing lacks, or, when
the base listing holds no row of the suite (a new suite, one the base's runner leaves out, a base whose listing
lost it), ``REMOVED not shown for <suite>: the base listing does not list it``. A removed test is shown, not
failed. A FILE that cannot be read, or lists no test, exits 2. ``carry`` writes and compares the listing the same
way with no suite of its own, for a run whose every compared suite another pipeline's pass proved.

``list`` (read-only check for a lane; needs no build directory and no run) applies the rules of ``check`` that
read only the checkout: the table rules of ``preflight``, each unittest suite's listing from its sources
(``sources.unittest_tests``), the declared skips of those suites, and the unrun-file rule with each other suite
counted as left out, less the CMake files, which only a built tree accounts for. It fails (exit 1) on the problems ``check`` reports for them. ``check`` stays the authority:
it reads the tests the runner loaded.

``--leave-out SUITE`` names a suite of ``suites()`` that the gate does not run on this host or in this scope.
``preflight`` reads no tree of it; ``check`` lists none of its tests, reads no record of it, and counts no
negative control of it against coverage. For the unrun-file rule, ``check`` counts a left-out ctest suite whose
tree is under ``<build-dir>`` as running the files its listing registers, as a run of it would, and fails when it
cannot list that tree. It counts any other left-out suite as running every tracked file under its ``source`` or
under a path its unittest arguments name. A name that is not a suite of ``suites()`` exits 2.

``--scoped`` marks a check of a gate scope's selection (``tools/run_all_suites.sh --suites``, the merge request
pipeline's scoped runs), which skips the unrun-file rule above. No ``tools/gate_scope.py`` rule scopes a change
to a native suite, and every cugeo-geometry path the rules do not name selects every suite, so a scoped change
adds or removes no file that rule counts. A scoped run builds no native tree, and a left-out native suite's tree
also covers files outside its ``source``, such as ``common/``. The next full gate checks the whole tree. A run
that leaves suites out only because its host lacks them omits ``--scoped`` and keeps the rule. So does a run
that ``tools/ci_gate.py`` narrows to a derived selection after building every tree: a change it narrows can add
or orphan a test file.

A suite with ``required`` test anchors is a partial qualification and requires ``--scoped``. Its listing
controls which run records and negative controls it checks; skip declarations for tests outside that selection
remain the full gate's responsibility. Required anchors must execute successfully, including when a skip
declaration exists. The full gate retains whole-suite listing, file coverage and declaration checks.

``unittest`` (test runner) runs a unittest suite as ``python -m unittest <arguments>`` would, from the project
root, writes a ``# root: <checkout>`` line and one record row per test (``test, tier, outcome, detail, file``;
outcome ``pass``, ``fail``, ``error`` or ``skip``) and exits as unittest does (0, 1, or 5 when no test ran). With
CUGEO_RUNNER_JOB_CPUS set to 3 or more, ``python-qualification`` runs whole test modules in at most
``(CUGEO_RUNNER_JOB_CPUS - 1) // 2`` fresh Python workers; otherwise every suite runs serially in this process
(``membership.unittests``). It removes the suite's prior record before it starts and writes the new one only after
every test and worker finished; a CUGEO_RUNNER_JOB_CPUS that is not a positive integer, a worker that crashes,
times out or returns an incomplete or foreign result, and a run unittest did not complete exit 2 with no record.

Run records: ctest ``<log-dir>/<suite>.junit.xml``; unittest ``<log-dir>/<suite>.tests.tsv``; cargo
``<log-dir>/cargo-test.log`` (run with ``--message-format=json-render-diagnostics``); live tests
``<log-dir>/live/summary.json`` beside the runner's listing ``<log-dir>/live/listing.tsv``. Every tree and record
must come from this checkout. Exit 0 pass, 1 fail, 2 usage or unreadable input.

Hand-written inputs in ``tests/membership/``, each with a reason: ``skips/<suite>/<test>.txt`` (one declared skip
per file, holding its one-line reason; a test name with ``*``, ``?`` or ``[`` is a glob), ``unrun.tsv``
(``path, reason``) and ``negative-controls.tsv`` (``guard, suite, test``; suite ``none`` waives the control and the
third column gives the reason). An unreadable skips directory is exit 2.

The modules in ``tools/membership/`` hold the rest, one concern each: ``tables`` (suites and the tables under
``tests/membership/``), ``unittests`` (the recording runner and its record), ``unittest_results`` (a test's
record row from unittest's callbacks), ``unittest_execution`` (native unittest inventory and completion
evidence), ``unittest_parallel`` (the qualification workers), ``ctest`` (a tree's
``--show-only=json-v1`` listing, tier labels, named files and runner selections), ``build_tree`` (CMake
regeneration and ``ninja -n``), ``records`` (ctest, cargo and live records), ``coverage`` (coverage and negative
controls), ``listings`` (the tests a suite's build lists) and ``sources`` (the tests of a unittest suite, read
from its sources).
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiers  # noqa: E402
from membership.build_tree import stale  # noqa: E402
from membership.coverage import controls_ran, coverage, read_controls, read_unrun  # noqa: E402
from membership.ctest import external_defect, listing, named_files, selections, show_only  # noqa: E402
from membership.listings import listed_tests  # noqa: E402
from membership.records import cargo_record, ctest_record, live_record  # noqa: E402
from membership.sources import suite_modules, unittest_tests  # noqa: E402
from membership.tables import (  # noqa: E402
    LISTING, SKIP_SUFFIX, SKIPS, Observed, Suite, Unreadable, read_listing, read_skips, skip_matches,
    skip_reason, suites, tracked, write_listing,
)
from fail_open import fail_open, repository_files  # noqa: E402
from tracker_references import tracker_references  # noqa: E402
from upstream_names import upstream_names  # noqa: E402
from membership.unittests import run_unittest, unittest_record  # noqa: E402
from native import native_suite  # noqa: E402

RECORD_ERRORS = (Unreadable, OSError, ValueError, ElementTree.ParseError)
COMMAND_FORMS_SUITE = "ctest-cugeo-geometry-cuda"
# Unittest suites with no nightly tier: no job runs one.
NO_NIGHTLY_SUITES = ("python-qualification", "python-documentation")
# The seconds a merge-tier ctest entry or unittest test is expected to take on the merge-train gate host, and the
# seconds over which a non-exempt one is flagged. Both only report.
BUDGET_SECONDS = 60
BUDGET_FLAG_SECONDS = 90


def tables(root: Path, problems: list[str]) -> tuple[dict, set[str], set[tuple[str, str]]]:
    """The declared skips, unrun.tsv paths and negative controls; table problems go to `problems`."""
    registry, files = suites(), tracked(root)
    skips = read_skips(root)
    for suite, test in skips:
        if suite in registry and registry[suite].whole_device:
            problems.append(f"{SKIPS / suite / (test + SKIP_SUFFIX)}: {suite} is a whole-device suite, whose every "
                            "test must execute; delete the declaration")
    return skips, read_unrun(root, files, problems), read_controls(root, files, set(registry), problems)


def preflight(root: Path, build: Path, left_out: frozenset[str] = frozenset()) -> int:
    problems: list[str] = []
    tables(root, problems)
    try:
        fail_open(root, repository_files(root), problems)
    except ValueError as error:
        problems.append(f"fail-open: {error}")
    try:
        tracker_references(root, problems)
    except ValueError as error:
        problems.append(f"tracker-references: {error}")
    try:
        upstream_names(root, problems)
    except ValueError as error:
        problems.append(f"upstream-names: {error}")
    for name, suite in suites().items():
        if not suite.prebuilt or name in left_out:
            continue
        tree = build / suite.tree
        try:
            tests = listing(root, suite, tree)
            for reason in stale(suite, tree, tests):
                problems.append(f"{name}: {tree} is not up to date: {reason}")
            for test in tests:
                if not test.get("command"):
                    problems.append(f"{name}: {test['name']}: ctest finds no command to run; its executable is not "
                                    "built")
            if name == COMMAND_FORMS_SUITE:
                cmake, ctest = native_suite.tree_cmake(tree), native_suite.tree_ctest(tree)
                for line in native_suite.tree_problems(show_only(suite, tree), tree, cmake=cmake, ctest=ctest):
                    problems.append(f"{name}: {line}: tools/native/native_suite.py refuses this test")
        except Unreadable as error:
            problems.append(str(error))
        except ValueError as error:
            problems.append(f"{name}: {error}")
    return report("test-membership preflight", problems)


def compare(name: str, kind: str, listed: dict[str, str | None], observed: dict[str, Observed], run_tier: str,
            skips: dict, problems: list[str], skipped: list[str], defects: dict[str, str] | None = None,
            whole_device: bool = False, required: tuple[str, ...] = ()) -> None:
    """Problems of one suite's run against its listing, test ID -> tier (None for a test its run reports but
    does not run: an ``#[ignore]`` cargo test), and `defects`, the external defect whose waiver a test's command
    declares. A test that declares one passes a skip only with that one waiver line in its output, whatever
    the declared skips hold. No skip of a `whole_device` suite passes. `skipped` gains a line per test that skipped
    under a declared skip or a confirmed waiver."""
    defects = defects or {}
    if not observed:
        problems.append(f"{name}: the run record lists no test")
    for test in required:
        if test not in listed or listed[test] is None or not tiers.runs(listed[test], run_tier):
            problems.append(f"{name}: required test {test} is absent from this tier")
    for test, tier in sorted(listed.items()):
        if name in NO_NIGHTLY_SUITES and tier == "nightly":
            problems.append(f"{name}: {test}: at tier nightly, but {name} has no nightly tier: no job runs one; give "
                            "the test tier merge")
        elif tier is not None and test not in observed and tiers.runs(tier, run_tier):
            problems.append(f"{name}: {test}: its build lists it at tier {tier}, but it did not run")
    for test in sorted(set(observed) - set(listed)):
        problems.append(f"{name}: {test}: the run names it, but its build does not list it")
    for test, seen in sorted(observed.items()):
        if test not in listed:
            continue
        if seen.tier is not None and seen.tier not in tiers.TIERS:
            problems.append(f"{name}: {test}: unknown tier {seen.tier!r}")
            continue
        if listed[test] is not None and seen.tier is not None and seen.tier != listed[test]:
            problems.append(f"{name}: {test}: ran at tier {seen.tier}, but its build lists it at {listed[test]}")
            continue
        if seen.tier is not None and not tiers.runs(seen.tier, run_tier):
            if seen.ran:
                problems.append(f"{name}: {test}: ran in a {run_tier} run but its tier is {seen.tier}")
            continue
        if seen.ran or kind == "cargo":
            continue
        if test in required:
            problems.append(f"{name}: {test}: required test skipped ({seen.detail})")
            continue
        if whole_device:
            problems.append(f"{name}: {test}: skipped ({seen.detail}) in a whole-device suite, whose every test must "
                            "execute")
            continue
        if test in defects:
            if seen.waivers == (defects[test],):
                skipped.append(f"{name}: {test}: {seen.detail} (waived: its output matched the external defect "
                               f"{defects[test]} in this run)")
            else:
                problems.append(f"{name}: {test}: skipped ({seen.detail}) without the waiver line of the external "
                                f"defect {defects[test]} it declares")
            continue
        reason = skip_reason(skips, name, test)
        if reason:
            skipped.append(f"{name}: {test}: {seen.detail} (waived: {reason})")
        else:
            problems.append(f"{name}: {test}: skipped ({seen.detail}) without a declared skip "
                            f"({SKIPS / name / (test + SKIP_SUFFIX)})")


def budget(name: str, observed: dict[str, Observed], slow: list[tuple[float, str]], over: list[str]) -> None:
    """Reports the entries of ctest or unittest suite `name`'s merge run that took over BUDGET_SECONDS: `slow` gains
    (seconds, line) for each, exempt or not, and `over` a line for each over BUDGET_FLAG_SECONDS without the
    ``budget:exempt`` label or ``budget_exempt`` argument. Every entry that ran is merge tier, which ``compare``
    enforces."""
    for test, seen in observed.items():
        if not seen.ran or seen.seconds <= BUDGET_SECONDS:
            continue
        slow.append((seen.seconds, f"{name}: {test}: {seen.seconds:.1f} s{' (budget:exempt)' if seen.exempt else ''}"))
        if seen.seconds > BUDGET_FLAG_SECONDS and not seen.exempt:
            over.append(f"{name}: {test}: {seen.seconds:.1f} s")


def ignored_cargo(listed: dict[str, str | None], observed: dict[str, dict[str, Observed]], skips: dict,
                  selected: set[str], problems: list[str], skipped: list[str]) -> None:
    """Every ``#[ignore]`` cargo test the build lists (tier None in `listed`), whether or not its run reports it,
    runs elsewhere or has a declared skip: a live test ``<target>::<test>`` of the run, or a ctest entry that ran or
    whose tier the run does not select (`selected`)."""
    live = observed.get("live-tests", {})
    cargo = observed.get("cargo-test", {})
    for test in sorted(test for test, tier in listed.items() if tier is None):
        seen = cargo.get(test)
        if seen and seen.ran:
            continue
        prefix, name = test.split("::", 1)
        reason = skip_reason(skips, "cargo-test", test)
        if reason:
            skipped.append(f"cargo-test: {test}: {seen.detail if seen else 'not in its run'} (waived: {reason})")
        elif f"{prefix.rsplit('/', 1)[-1]}::{name}" not in live and test not in selected:
            problems.append(f"cargo-test: {test}: #[ignore] and run by no live test or ctest entry; run it, or give "
                            "it a declared skip")


def unmatched_skips(skips: dict, listings: dict[str, dict[str, str | None]], problems: list[str]) -> None:
    """A problem for each declared skip of a suite in `listings` that no test of that suite's listing matches."""
    for (suite, pattern), _ in skips.items():
        if suite in listings and not any(skip_matches(pattern, test) for test in listings[suite]):
            problems.append(f"{suite}: {pattern}: a declared skip, but its build lists no such test; delete "
                            f"{SKIPS / suite / (pattern + SKIP_SUFFIX)}")


def run_record(root: Path, logs: Path, name: str, suite: Suite) -> tuple[dict[str, Observed], set[str]]:
    """The observed tests of `suite` in `logs` and the files a unittest record names."""
    if suite.kind == "ctest":
        return ctest_record(logs / f"{name}.junit.xml"), set()
    if suite.kind == "unittest":
        return unittest_record(root, logs / f"{name}.tests.tsv")
    if suite.kind == "cargo":
        return cargo_record(root, logs / "cargo-test.log"), set()
    return live_record(logs / "live/summary.json"), set()


def check(root: Path, build: Path, logs: Path, run_tier: str, left_out: frozenset[str] = frozenset(),
          scoped: bool = False, base: Path | None = None, carried: Path | None = None) -> int:
    registry = suites()
    partial = {name for name, suite in registry.items() if suite.required and name not in left_out}
    if partial and not scoped:
        raise Unreadable("a partial qualification requires --scoped membership")
    base_listing = read_listing(base) if base else None
    carried_listing = read_listing(carried) if carried else {}
    problems: list[str] = []
    skipped: list[str] = []
    slow: list[tuple[float, str]] = []
    over: list[str] = []
    skips, unrun, controls = tables(root, problems)
    observed: dict[str, dict[str, Observed]] = {}
    listings: dict[str, dict[str, str | None]] = {}
    covered: set[str] = set()
    selected: set[str] = set()
    checkout = tracked(root)
    for name, suite in registry.items():
        if name in left_out:
            controls = {control for control in controls if control[0] != name}
            if suite.kind == "ctest" and (build / suite.tree).is_dir():
                try:
                    covered |= {path for test in listing(root, suite, build / suite.tree)
                                for path in named_files(root, test)}
                except RECORD_ERRORS as error:  # fail-open-ok: a problem
                    problems.append(f"{name}: left out, but its built tree cannot be listed: {error}")
                continue
            covered |= held_files(suite, checkout)
            continue
        defects: dict[str, str] = {}
        try:
            listed, tests = listed_tests(root, build, logs, suite, problems)
        except RECORD_ERRORS as error:  # fail-open-ok: a problem
            problems.append(f"{name}: its build's test listing cannot be read: {error}")
            continue
        if not listed:
            problems.append(f"{name}: its build lists no test")
            continue
        listings[name] = listed
        try:
            if name == "ctest-cugeo-geometry-cudf" and suite.required:
                from membership.qualification import archived_identity
                archived_identity(build, logs / f"{name}.identity.json")
            seen, files = run_record(root, logs, name, suite)
            covered |= files
            for test in tests:
                covered |= named_files(root, test)
                if defect := external_defect(name, test):
                    defects[test["name"]] = defect
            if tests:
                unselected = {test for test, tier in listed.items() if tier and not tiers.runs(tier, run_tier)}
                selected |= {test_id for test_id, entry in selections(root, name, tests)
                             if entry in unselected or (entry in seen and seen[entry].ran)}
        except RECORD_ERRORS as error:  # fail-open-ok: a problem
            problems.append(f"{name}: no usable run record: {error}")
            continue
        observed[name] = seen
        compare(name, suite.kind, listed, seen, run_tier, skips, problems, skipped, defects, suite.whole_device, suite.required)
        if suite.kind in ("ctest", "unittest") and run_tier == "merge":
            budget(name, seen, slow, over)
    ignored_cargo(listings.get("cargo-test", {}), observed, skips, selected, problems, skipped)
    unmatched_skips(skips, {name: listed for name, listed in listings.items() if name not in partial}, problems)
    controls = {(name, test) for name, test in controls if name not in partial or test in listings.get(name, {})}
    if not scoped:
        coverage(root, checkout, covered, unrun, problems)
    controls_ran(controls, observed, problems)
    publish(logs, listings, carried_listing, base_listing)
    for line in skipped:
        print(f"SKIP {line}")
    for _, line in sorted(slow, reverse=True):
        print(f"SLOW {line}")
    for line in sorted(over):
        print(f"OVER {line}")
    return report("test-membership", problems)


def held_files(suite: Suite, checkout: list[str]) -> set[str]:
    """The tracked files under `suite`'s source or a path its unittest arguments name, which a left-out suite
    counts as running."""
    held = {suite.source, *suite.argv} - {""}
    return {path for path in checkout if any(path == root_ or path.startswith(f"{root_}/") for root_ in held)}


def listed(root: Path) -> int:
    """``list`` (module docstring)."""
    problems: list[str] = []
    skips, unrun, _ = tables(root, problems)
    listings: dict[str, dict[str, str | None]] = {}
    checkout = tracked(root)
    covered = {path for path in checkout if path.rsplit("/", 1)[-1] == "CMakeLists.txt" or path.endswith(".cmake")}
    for name, suite in suites().items():
        if suite.kind != "unittest":
            covered |= held_files(suite, checkout)
            continue
        try:
            listings[name] = dict(unittest_tests(root, suite))
            modules = suite_modules(root, suite)[0]
        except Unreadable as error:  # fail-open-ok: a problem
            problems.append(f"{name}: its build's test listing cannot be read: {error}")
            continue
        covered |= {path.relative_to(root).as_posix() for module, path in modules
                    if any(test.startswith(f"{module}.") for test in listings[name])}
    unmatched_skips(skips, listings, problems)
    coverage(root, checkout, covered, unrun, problems)
    return report("test-membership list", problems)


def publish(logs: Path, listings: dict[str, dict[str, str | None]], carried: dict[str, dict[str, str | None]],
            base: dict[str, dict[str, str | None]] | None) -> None:
    """Writes the commit's listing (module docstring) to `logs` and, with a `base`, prints its removed tests."""
    compared = listings | {name: listed for name, listed in carried.items() if name not in listings}
    written = (base or {}) | compared
    write_listing(logs / LISTING, written)
    if base is None:
        return
    gone = 0
    for name, listed in sorted(compared.items()):
        if name not in base:
            print(f"REMOVED not shown for {name}: the base listing does not list it")
            continue
        for test in sorted(set(base[name]) - set(listed)):
            print(f"REMOVED {name}: {test}")
            gone += 1
    print(f"test-membership: {gone} tests the base listing holds are no longer listed")


def report(label: str, problems: list[str]) -> int:
    for problem in problems:
        print(f"FAIL {problem}")
    print(f"{label}: {len(problems)} problems")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    pre = commands.add_parser("preflight")
    chk = commands.add_parser("check")
    chk.add_argument("--tier", choices=tiers.TIERS, default=None)
    chk.add_argument("--scoped", action="store_true")
    car = commands.add_parser("carry")
    for command in (chk, car):
        command.add_argument("--base-listing", type=Path, help="print the tests this listing of the base holds that "
                             "the commit's listing lacks")
        command.add_argument("--carried", type=Path, help="the listing of the suites another pipeline's pass proved")
    for command in (pre, chk):
        command.add_argument("--leave-out", action="append", default=[], choices=list(suites()), metavar="SUITE")
    pre.add_argument("build", type=Path)
    chk.add_argument("build", type=Path)
    chk.add_argument("logs", type=Path)
    car.add_argument("logs", type=Path)
    commands.add_parser("list")
    run = commands.add_parser("unittest")
    run.add_argument("suite")
    run.add_argument("logs", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.command == "preflight":
            return preflight(root, args.build.resolve(), frozenset(args.leave_out))
        if args.command == "check":
            return check(root, args.build.resolve(), args.logs.resolve(), args.tier or tiers.selected(),
                         frozenset(args.leave_out), args.scoped, args.base_listing, args.carried)
        if args.command == "list":
            return listed(root)
        if args.command == "carry":
            publish(args.logs.resolve(), {}, read_listing(args.carried) if args.carried else {},
                    read_listing(args.base_listing) if args.base_listing else None)
            return 0
        registry = suites()
        if registry.get(args.suite, Suite("", "")).kind != "unittest":
            raise Unreadable(f"{args.suite} is not a unittest suite; suites: {', '.join(registry)}")
        return run_unittest(root, registry[args.suite], args.logs.resolve())
    except Unreadable as error:
        print(f"test-membership: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
