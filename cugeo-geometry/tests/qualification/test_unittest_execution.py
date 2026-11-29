# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native unittest fixtures and corrupt execution-evidence rejection."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from membership.unittest_execution import ExecutionResult, InventoryLoader, NativeSummary, inventory, validate
from membership import unittest_results, unittests
from membership.unittest_results import RecordingResult
from membership.tables import Unreadable

BASIC = "class Checks(unittest.TestCase):\n    def test_ok(self): pass\n"


class NativeExecutionTests(unittest.TestCase):
    maxDiff = None
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "tests/qualification"
        self.directory.mkdir(parents=True)

    def load(self, source, name="test_native"):
        path = self.directory / f"{name}.py"
        path.write_text("import unittest\n" + source)
        # A rewrite of equal size within the bytecode mtime resolution would otherwise import the old source.
        for cached in (self.directory / "__pycache__").glob(f"{name}.*.pyc"):
            cached.unlink()
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(module)
        loader = InventoryLoader()
        return loader.loadTestsFromModule(module), loader

    def execute(self, source=BASIC, eligible=True):
        suite, loader = self.load(source)
        plan = inventory(suite, loader)
        self.assertEqual(plan is not None, eligible)
        resultclass = partial(ExecutionResult, root=self.root, plan=plan) if plan else partial(RecordingResult, root=self.root)
        result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=resultclass).run(suite)
        if plan is not None:
            result.finish()
        return result

    def check_fixture(self, source, expected, exit_code, eligible=True):
        suite, _ = self.load(source)
        native = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        result = self.execute(source, eligible)
        self.assertEqual(result.outcomes, expected)
        self.assertEqual((result.testsRun, result.wasSuccessful(), len(result.skipped), len(result.errors)),
                         (native.testsRun, native.wasSuccessful(), len(native.skipped), len(native.errors)))
        self.assertEqual(NativeSummary.capture(result).exit_code(), exit_code)
        done = subprocess.run([sys.executable, str(ROOT / "tools/test_membership.py"), "--root", str(self.root),
                               "unittest", "python-qualification", str(self.root / "logs")],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, exit_code, done.stdout + done.stderr)
        lines = (self.root / "logs/python-qualification.tests.tsv").read_text().splitlines()
        self.assertEqual(lines[:2], [f"# root: {self.root}", "test\ttier\toutcome\tdetail\tfile\tseconds\texempt"])
        rows = [line.split("\t") for line in lines[2:]]
        self.assertEqual([row[:5] for row in rows], [
            [name, tier, outcome, detail or "-", file or "-"] for name, (tier, outcome, detail, file) in sorted(expected.items())])
        for row in rows:
            if row[4] == "-":
                self.assertEqual(row[5], "-", row)
                self.assertIn(row[2], ("error", "skip"), row)
            else:
                self.assertGreaterEqual(float(row[5]), 0, row)
            self.assertEqual(row[6], "-")
        return result

    def record_rows(self, source: str) -> dict[str, list[str]]:
        """The record that the runner writes for `source`, by test ID."""
        self.load(source)
        done = subprocess.run([sys.executable, str(ROOT / "tools/test_membership.py"), "--root", str(self.root),
                               "unittest", "python-qualification", str(self.root / "logs")],
                              capture_output=True, text=True, timeout=30)
        self.assertIn(done.returncode, (0, 1), done.stdout + done.stderr)
        lines = (self.root / "logs/python-qualification.tests.tsv").read_text().splitlines()
        return {fields[0]: fields for fields in (line.split("\t") for line in lines[2:])}

    def test_the_record_holds_each_test_s_seconds_and_only_a_fixture_row_holds_none(self) -> None:
        rows = self.record_rows("import time\nclass Slow(unittest.TestCase):\n    def test_sleeps(self): time.sleep(0.3)\n"
                                "class Broken(unittest.TestCase):\n    @classmethod\n"
                                "    def setUpClass(cls): raise RuntimeError('setup')\n    def test_blocked(self): pass\n")
        self.assertEqual(sorted(rows), ["setUpClass (test_native.Broken)", "test_native.Slow.test_sleeps"])
        self.assertGreaterEqual(float(rows["test_native.Slow.test_sleeps"][5]), 0.3)
        self.assertEqual(rows["setUpClass (test_native.Broken)"][5], "-")
        observed, _ = unittests.unittest_record(self.root, self.root / "logs/python-qualification.tests.tsv")
        self.assertGreaterEqual(observed["test_native.Slow.test_sleeps"].seconds, 0.3)
        self.assertEqual(observed["setUpClass (test_native.Broken)"].seconds, 0.0)

    def module_lines(self, sources: dict[str, str], order: list[tuple[str, str]] | None = None) -> list[str]:
        """The MODULE lines of running the files `sources` (name to module source) in one run, on a clock that only
        the tests advance (`fixture_clock.now`); `order` runs the named (file, test) pairs instead, in that order."""
        clock = types.SimpleNamespace(now=0.0, seen="")
        sys.modules["fixture_clock"] = clock
        self.addCleanup(sys.modules.pop, "fixture_clock", None)
        loaded = {name: self.load("import fixture_clock as c\n" + source, name) for name, source in sources.items()}
        stream = io.StringIO()
        clock.output = stream.getvalue
        modules = [module for _, loader in loaded.values() for module in loader.modules]
        resultclass = partial(RecordingResult, root=self.root, modules=modules)
        if order is None:
            suite = unittest.TestSuite([suite for suite, _ in loaded.values()])
        else:
            tests = {(name, test.id().split(".")[-1]): test for name, (found, _) in loaded.items()
                     for group in found for test in group}
            suite = unittest.TestSuite(tests[pair] for pair in order)
        with mock.patch.object(unittest_results, "time", types.SimpleNamespace(monotonic=lambda: clock.now)):
            self.result = unittest.TextTestRunner(stream=stream, resultclass=resultclass).run(suite)
        self.clock = clock
        return [line for line in stream.getvalue().splitlines() if line.startswith("MODULE ")]

    def line(self, name: str, tests: int, seconds: float) -> str:
        return f"MODULE tests/qualification/{name}.py {tests} tests {seconds:.1f} s"

    OK = "class Checks(unittest.TestCase):\n    def test_ok(self): c.now += 1\n"
    TWO = OK + "    def test_two(self): c.now += 2\n"

    def test_every_file_gets_one_line_in_order_with_its_test_count(self) -> None:
        lines = self.module_lines({"test_first": self.TWO, "test_second": self.OK})
        self.assertEqual(lines, [self.line("test_first", 2, 3.0), self.line("test_second", 1, 1.0)])

    def test_a_file_that_runs_again_gets_another_line_for_each_run(self) -> None:
        order = [("test_a", "test_ok"), ("test_b", "test_ok"), ("test_a", "test_two")]
        lines = self.module_lines({"test_a": self.TWO, "test_b": self.OK}, order)
        self.assertEqual(lines, [self.line("test_a", 1, 1.0), self.line("test_b", 1, 1.0), self.line("test_a", 1, 2.0)])

    def test_each_test_records_its_own_seconds_and_a_budget_exemption(self) -> None:
        source = ("import tiers\nclass Checks(unittest.TestCase):\n"
                  "    def test_one(self): c.now += 1.5\n"
                  "    @tiers.tier('merge', budget_exempt='needs the whole corpus')\n"
                  "    def test_two(self): c.now += 120\n")
        self.module_lines({"test_timed": source})
        self.assertEqual(self.result.timing, {"test_timed.Checks.test_one": (1.5, False),
                                              "test_timed.Checks.test_two": (120.0, True)})

    def test_fixtures_are_not_attributed_to_a_file(self) -> None:
        source = ("def setUpModule(): c.now += 100\ndef tearDownModule(): c.now += 100\n"
                  "class Checks(unittest.TestCase):\n"
                  "    @classmethod\n    def setUpClass(cls): c.now += 100\n    def test_ok(self): c.now += 1\n")
        self.assertEqual(self.module_lines({"test_fixtures": source}), [self.line("test_fixtures", 1, 1.0)])

    def test_a_file_whose_setup_errors_or_skips_gets_a_line_naming_it(self) -> None:
        for name, source in (
                ("module_error", "def setUpModule(): raise RuntimeError('setup')\n" + self.OK),
                ("class_error", "class A(unittest.TestCase):\n    @classmethod\n"
                                "    def setUpClass(cls): raise RuntimeError('setup')\n    def test_a(self): pass\n"),
                ("module_skip", "def setUpModule(): raise unittest.SkipTest('no service')\n" + self.OK),
                ("class_skip", "class A(unittest.TestCase):\n    @classmethod\n"
                               "    def setUpClass(cls): raise unittest.SkipTest('no service')\n"
                               "    def test_a(self): pass\n")):
            with self.subTest(name):
                lines = self.module_lines({"test_before": self.OK, f"test_{name}": source, "test_after": self.OK})
                self.assertEqual(lines, [self.line("test_before", 1, 1.0), self.line(f"test_{name}", 0, 0.0),
                                         self.line("test_after", 1, 1.0)])

    def test_a_file_with_no_tests_gets_a_line(self) -> None:
        lines = self.module_lines({"test_before": self.OK, "test_empty": "VALUE = 1\n", "test_after": self.OK})
        self.assertEqual(lines, [self.line("test_before", 1, 1.0), self.line("test_after", 1, 1.0),
                                 self.line("test_empty", 0, 0.0)])

    def test_a_test_whose_only_result_is_a_skipped_subtest_counts(self) -> None:
        source = ("class Checks(unittest.TestCase):\n    def test_skipped(self):\n"
                  "        with self.subTest('part'):\n            self.skipTest('no service')\n")
        self.assertEqual(self.module_lines({"test_sub": source}), [self.line("test_sub", 1, 0.0)])

    def test_a_file_line_is_written_before_the_next_file_runs(self) -> None:
        second = ("class Checks(unittest.TestCase):\n    def test_seen(self): c.seen = c.output()\n")
        self.module_lines({"test_first": self.OK, "test_second": second})
        self.assertIn(self.line("test_first", 1, 1.0), self.clock.seen)
        self.assertNotIn("test_second.py", self.clock.seen)

    def test_leaf_subtest_xfail_tiers_and_cleanup_rows(self):
        source = '''
def boom(): raise RuntimeError('failure')
class Checks(unittest.TestCase):
    cugeo_test_tier = 'nightly'
    def test_ok(self): pass
    def test_fail(self): self.fail('failure')
    def test_error(self): boom()
    def test_skip(self): self.skipTest('why\\t skip')
    @unittest.expectedFailure
    def test_xfail(self): self.fail('expected')
    @unittest.expectedFailure
    def test_unexpected(self): pass
    def test_subfail(self):
        for row in (1, 2):
            with self.subTest(row=row): self.fail('failure')
        with self.subTest(row=3): pass
    def test_suberror(self):
        with self.subTest(row=1): boom()
    def test_subskip(self):
        with self.subTest(row=1): self.skipTest('row skip')
    def test_submixed(self):
        with self.subTest(row=1): self.skipTest('row skip')
        with self.subTest(row=2): pass
    def test_cleanup(self):
        self.addCleanup(boom)
        self.addCleanup(boom)
Checks.test_ok.cugeo_test_tier = 'on-demand'
'''
        expected = {f"test_native.Checks.test_{name}": (tier, outcome, detail, "tests/qualification/test_native.py")
                    for name, tier, outcome, detail in (
                        ("ok", "on-demand", "pass", ""), ("fail", "nightly", "fail", ""),
                        ("error", "nightly", "error", ""), ("skip", "nightly", "skip", "why skip"),
                        ("xfail", "nightly", "pass", ""), ("unexpected", "nightly", "fail", ""),
                        ("subfail", "nightly", "fail", ""), ("suberror", "nightly", "fail", ""),
                        ("submixed", "nightly", "pass", ""),
                        ("cleanup", "nightly", "error", ""))}
        for name in ("subskip", "submixed"):
            expected[f"test_native.Checks.test_{name} (row=1)"] = ("merge", "skip", "row skip", None)
        self.check_fixture(source, expected, 1)

    def test_native_module_class_fixture_errors_skips_and_repeated_cleanups(self):
        for scope in ("Module", "Class"):
            for phase in ("setup", "teardown", "cleanup", "setup_cleanup", "teardown_cleanup"):
                for exception, outcome, detail in (("RuntimeError", "error", ""), ("unittest.SkipTest", "skip", "fixture")):
                    with self.subTest(scope=scope, phase=phase, exception=exception):
                        setup = []
                        if "cleanup" in phase:
                            call = "unittest.addModuleCleanup(boom)" if scope == "Module" else "cls.addClassCleanup(boom)"
                            setup += [call, call]
                        if phase.startswith("setup"):
                            setup += ["boom()"]
                        functions = {f"setUp{scope}": setup or ["pass"]}
                        if phase.startswith("teardown"):
                            functions[f"tearDown{scope}"] = ["boom()"]
                        source = f"def boom(): raise {exception}('fixture')\n" + BASIC
                        for name, body in functions.items():
                            prefix = "" if scope == "Module" else "    @classmethod\n    "
                            indent = "    " if scope == "Module" else "        "
                            source += prefix + f"def {name}({'cls' if scope == 'Class' else ''}):\n"
                            source += "".join(indent + line + "\n" for line in body)
                        fixture = f"{'setUp' if phase.startswith('setup') else 'tearDown'}{scope} (test_native"
                        fixture += ".Checks)" if scope == "Class" else ")"
                        expected = {fixture: ("merge", outcome, detail, None)}
                        blocked = phase.startswith("setup")
                        if not blocked:
                            expected["test_native.Checks.test_ok"] = (
                                "merge", "pass", "", "tests/qualification/test_native.py")
                        self.check_fixture(source, expected, 0 if outcome == "skip" else (5 if blocked else 1))

    def test_empty_and_successful_native_exits(self):
        self.check_fixture("", {}, 5)
        self.check_fixture(BASIC, {"test_native.Checks.test_ok": (
            "merge", "pass", "", "tests/qualification/test_native.py")}, 0)

    def test_corrupt_execution_ownership_rows_counters_and_completion_fail_closed(self):
        result = self.execute()
        events, final = result.events, result.final
        corruptions = [([], {}, NativeSummary(0, 0, 0, True)), ([], {}, final), (events[:-1], result.outcomes, final),
                       (events + events, result.outcomes, final), (events, {}, final), (events, result.outcomes, None)]
        row = events[1]
        corruptions.append(([events[0], replace(row, subject=type(row.subject)("test_ok")), events[2]],
                            result.outcomes, final))
        for field, value in (("owner", "foreign"), ("test", "foreign"), ("kind", "foreign"), ("subject", None)):
            corruptions.append(([events[0], replace(row, **{field: value}), events[2]], result.outcomes, final))
        for field, value in (("tests_run", 0), ("skipped", 1), ("unsuccessful", 1), ("successful", False)):
            corruptions.append((events, result.outcomes, replace(final, **{field: value})))
        for broken, rows, summary in corruptions:
            with self.subTest(events=broken, summary=summary), self.assertRaises(Unreadable):
                validate(result.plan, broken, rows, summary)

        leaf = next(iter(result.plan.leaves.values()))
        for leaves in ([], [leaf, leaf]):
            broken = unittest.TextTestRunner(stream=io.StringIO(), resultclass=partial(
                ExecutionResult, root=self.root, plan=result.plan)).run(unittest.TestSuite(leaves))
            with self.assertRaises(Unreadable):
                broken.finish()

    def test_teardown_and_foreign_holders_cannot_explain_missing_leaves(self):
        result = self.execute()
        holder = unittest.suite._ErrorHolder("tearDownClass (test_native.Checks)")
        with self.assertRaises(Unreadable):
            result.note(unittest.suite._ErrorHolder("setUpClass (foreign.Checks)"), "error")
        result.note(holder, "error")
        fixture_event = result.events[-1]
        with self.assertRaises(Unreadable):
            validate(result.plan, [fixture_event], {holder.id(): fixture_event.row}, replace(result.final, tests_run=0))
        other = type(next(iter(result.plan.leaves.values())))('test_ok')
        with self.assertRaises(Unreadable):
            result.startTest(other)

    def test_custom_loading_suites_repeated_modules_and_loader_errors_fall_back(self):
        suite, loader = self.load(BASIC)
        class Custom(unittest.TestSuite):
            def run(self, result):
                return super().run(result)
        leaf = next(iter(next(iter(suite))))
        other, _ = self.load(BASIC, "test_other")
        other_leaf = next(iter(next(iter(other))))
        for candidate in (Custom([leaf]), unittest.TestSuite([leaf, leaf]),
                          unittest.TestSuite([leaf, other_leaf, type(leaf)('test_ok')]),
                          loader.loadTestsFromName("module_that_does_not_exist")):
            self.assertIsNone(inventory(candidate, loader))
        source = """class ClassC(unittest.TestCase):
    def test_one(self): pass
    def test_two(self): pass
class ClassD(unittest.TestCase):
    def test_one(self): pass
"""
        self.load(source, "module_a")
        self.load(source, "module_b")
        a, b = (sys.modules[name] for name in ("module_a", "module_b"))
        for leaves in ((a.ClassC("test_one"), b.ClassC("test_one"), a.ClassC("test_two")),
                       (a.ClassC("test_one"), b.ClassC("test_one"), a.ClassD("test_one")),
                       (a.ClassC("test_one"), a.ClassD("test_one"), a.ClassC("test_two"))):
            with self.subTest(ids=[leaf.id() for leaf in leaves]):
                self.assertEqual(len({leaf.id() for leaf in leaves}), len(leaves))
                self.assertIsNone(inventory(unittest.TestSuite(leaves), InventoryLoader()))
        (self.directory / "test_other.py").unlink()
        source = BASIC + "\ndef load_tests(loader, tests, pattern):\n    return unittest.TestSuite([tests, loader.loadTestsFromTestCase(Checks)])\n"
        suite, loader = self.load(source)
        self.assertIsNone(inventory(suite, loader))
        self.check_fixture(source, {"test_native.Checks.test_ok": (
            "merge", "pass", "", "tests/qualification/test_native.py")}, 0, eligible=False)

    def test_custom_suite_native_callbacks_remain_unsplit(self):
        source = BASIC + """
class Custom(unittest.TestSuite):
    def run(self, result):
        result.addSkip(unittest.suite._ErrorHolder('custom suite'), 'custom')
        return super().run(result)
def load_tests(loader, tests, pattern): return Custom([tests])
"""
        self.check_fixture(source, {
            "test_native.Checks.test_ok": ("merge", "pass", "", "tests/qualification/test_native.py"),
            "custom suite": ("merge", "skip", "custom", None)}, 0, eligible=False)

    def test_setup_skip_blocks_only_its_own_class(self):
        source = BASIC + """
class Blocked(unittest.TestCase):
    @classmethod
    def setUpClass(cls): raise unittest.SkipTest('blocked')
    def test_blocked(self): self.fail('unreachable')
"""
        self.check_fixture(source, {
            "test_native.Checks.test_ok": ("merge", "pass", "", "tests/qualification/test_native.py"),
            "setUpClass (test_native.Blocked)": ("merge", "skip", "blocked", None)}, 0)

    def test_failed_setup_cannot_also_complete_teardown(self):
        source = BASIC + "    @classmethod\n    def setUpClass(cls): raise unittest.SkipTest('blocked')\n"
        result = self.execute(source)
        holder = unittest.suite._ErrorHolder('tearDownClass (test_native.Checks)')
        result.note(holder, 'error')
        with self.assertRaises(Unreadable):
            validate(result.plan, result.events, result.outcomes, NativeSummary(0, 1, 1, False))
