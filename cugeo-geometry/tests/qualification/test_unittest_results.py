# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check serial unittest outcomes through the membership CLI and its TSV record."""

import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/test_membership.py"


class UnittestResultsTests(unittest.TestCase):
    def run_fixture(self, source: str, exit_code: int, outcome: str) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            tests = root / "tests/qualification"
            tests.mkdir(parents=True)
            (tests / "test_case.py").write_text(textwrap.dedent(source))
            logs = Path(temporary) / "logs"
            environment = os.environ.copy()
            environment.pop("CUGEO_RUNNER_JOB_CPUS", None)
            environment.pop("CUGEO_TEST_TIER", None)
            done = subprocess.run(
                [sys.executable, str(TOOL), "--root", str(root), "unittest", "python-qualification", str(logs)],
                capture_output=True, text=True, env=environment, timeout=30,
            )
            self.assertEqual(done.returncode, exit_code, done.stdout + done.stderr)
            rows = (logs / "python-qualification.tests.tsv").read_text().splitlines()
            self.assertEqual(rows[:2], [f"# root: {root.resolve()}", "test\ttier\toutcome\tdetail\tfile\tseconds\texempt"])
            self.assertEqual([row.split("\t")[:3] for row in rows[2:]],
                             [["test_case.Checks.test_case", "merge", outcome]])

    def test_expected_failure_records_pass(self) -> None:
        self.run_fixture("""\
            import unittest
            class Checks(unittest.TestCase):
                @unittest.expectedFailure
                def test_case(self):
                    self.fail("expected")
            def load_tests(loader, tests, pattern):
                return tests
            """, 0, "pass")

    def test_unexpected_success_records_fail(self) -> None:
        self.run_fixture("""\
            import unittest
            class Checks(unittest.TestCase):
                @unittest.expectedFailure
                def test_case(self):
                    pass
            def load_tests(loader, tests, pattern):
                return tests
            """, 1, "fail")

    def test_failed_subtest_records_fail(self) -> None:
        self.run_fixture("""\
            import unittest
            class Checks(unittest.TestCase):
                def test_case(self):
                    with self.subTest(value=1):
                        self.fail("failed subtest")
                    with self.subTest(value=2):
                        pass
            def load_tests(loader, tests, pattern):
                return tests
            """, 1, "fail")

    def test_later_success_preserves_failure_or_error(self) -> None:
        for statement, outcome in (("self.fail('failure')", "fail"), ("raise ValueError('error')", "error")):
            with self.subTest(outcome=outcome):
                self.run_fixture(f"""\
                    import unittest
                    class Checks(unittest.TestCase):
                        runs = 0
                        def test_case(self):
                            type(self).runs += 1
                            if type(self).runs == 1:
                                {statement}
                    def load_tests(loader, tests, pattern):
                        return unittest.TestSuite([Checks('test_case'), Checks('test_case')])
                    """, 1, outcome)

    def test_the_result_class_uses_no_private_unittest_name(self) -> None:
        tree = ast.parse((ROOT / "tools/membership/unittest_results.py").read_text())
        private = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                base = node.value
                while isinstance(base, ast.Attribute):
                    base = base.value
                if isinstance(base, ast.Name) and base.id == "unittest":
                    private.append(f"unittest...{node.attr} at line {node.lineno}")
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "unittest":
                private += [f"{alias.name} imported at line {node.lineno}" for alias in node.names
                            if alias.name.startswith("_")]
        self.assertEqual(private, [])
