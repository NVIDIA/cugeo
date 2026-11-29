# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier controls for incomplete or unavailable required GPU evidence."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tools.cugeo_proj_dev.qa.merge_gpu import (
    NIGHTLY_GRID_GUARD, Run, native_results, oracle_selection, require_completion, python_results,
)


class MergeGpuReports(unittest.TestCase):
    def test_oracle_selection_defers_only_the_grid_guard_and_rejects_core_failures_and_skips(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            tests = directory / "python_tests"
            tests.mkdir()
            (directory / "pytest.ini").write_text("[pytest]\n")
            (tests / "test_plan_per_point.py").write_text(
                "class TestPlanPerPoint:\n"
                "    def test_candidates_needing_absent_grids_are_untested(self):\n"
                "        assert False, 'nightly grid guard executed during merge'\n"
                "    def test_other_core_oracle(self):\n"
                "        assert 1 == 1\n"
            )
            (tests / "test_utm_domain.py").write_text("def test_core():\n    assert 1 == 1\n")
            completion, junit = directory / "completion.json", directory / "pytest.junit.xml"
            env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2] / "tools"))),
                   "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
                   "CUGEO_GPU_PYTEST_RECORD": str(completion)}
            env.pop("PYTEST_ADDOPTS", None)
            for outcome, body in (("passed", "assert 1 == 1"), ("failed", "assert 1 == 2"),
                                  ("skipped", "import pytest; pytest.skip('ordinary oracle unavailable')")):
                with self.subTest(outcome=outcome):
                    (tests / "test_srid_routes.py").write_text(f"def test_core():\n    {body}\n")
                    result = subprocess.run(
                        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                         "-p", "gpu_results", f"--junitxml={junit}", *oracle_selection()],
                        cwd=directory, env=env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 1 if outcome == "failed" else 0,
                                     result.stdout + result.stderr)
                    selected = json.loads(completion.read_text())["selected"]
                    self.assertNotIn(NIGHTLY_GRID_GUARD, selected)
                    self.assertEqual(set(selected), {
                        "python_tests/test_srid_routes.py::test_core",
                        "python_tests/test_plan_per_point.py::TestPlanPerPoint::test_other_core_oracle",
                        "python_tests/test_utm_domain.py::test_core",
                    })
                    if outcome == "passed":
                        require_completion(completion)
                        python_results(junit)
                    else:
                        with self.assertRaises(ValueError):
                            require_completion(completion)
                        with self.assertRaises(ValueError):
                            python_results(junit)

    def test_partial_python_execution_cannot_pass_with_a_passing_junit_fragment(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "completion.json"
            passing = {"selected": ["a", "b"], "outcomes": {"a": "passed", "b": "passed"}, "exit": 0}
            path.write_text(json.dumps(passing))
            require_completion(path)
            for change in ({"selected": []}, {"outcomes": {"a": "passed"}}, {"exit": 2},
                           {"outcomes": {"a": "passed", "b": "unknown"}},
                           {"outcomes": {"a": "passed", "b": "skipped"}}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    path.write_text(json.dumps(passing | change))
                    require_completion(path)

    def test_native_results_require_every_selected_live_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "expected.txt").write_text("native_a\nnative_b\n")
            (directory / "results.tsv").write_text("native_a\t0\nnative_b\t0\n")
            for name in ("native_a", "native_b"):
                (directory / f"{name}.log").write_text("PASS: live comparison\n")
            self.assertEqual(native_results(directory), [("native_a", ""), ("native_b", "")])
            for output in ("", "unknown result\n", "PASS\nUNTESTED: missing SDK\n", "SKIP device unavailable\n"):
                with self.subTest(output=output):
                    (directory / "native_b.log").write_text(output)
                    self.assertTrue(native_results(directory)[1][1])
            (directory / "native_b.log").write_text("PASS\n")
            for status in ("1", "77", "78", "124"):
                with self.subTest(status=status):
                    (directory / "results.tsv").write_text(f"native_a\t0\nnative_b\t{status}\n")
                    self.assertTrue(native_results(directory)[1][1])
            (directory / "results.tsv").write_text("native_a\t0\n")
            self.assertTrue(native_results(directory)[1][1])
            for rows in ("unknown\t0\n", "native_a\tPASS\n", "native_a\t0\nnative_a\t0\n"):
                with self.subTest(rows=rows):
                    (directory / "results.tsv").write_text(rows)
                    with self.assertRaises(ValueError):
                        native_results(directory)
            (directory / "expected.txt").write_text("")
            (directory / "results.tsv").write_text("")
            with self.assertRaises(ValueError):
                native_results(directory)

    def test_python_results_fail_closed_and_keep_readable_junit_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pytest.junit.xml"
            passing = '<testsuite tests="1" failures="0" errors="0" skipped="0"><testcase name="live"/></testsuite>'
            path.write_text(passing)
            self.assertEqual(python_results(path)["tests"], 1)
            for report in (
                '<testsuites/>', '<testsuite tests="0" failures="0" errors="0" skipped="0"/>',
                passing.replace('tests="1"', 'tests="0"'),
                passing.replace('/>', '><skipped message="no device"/></testcase>'),
                passing.replace('/>', '><unknown/></testcase>'),
                passing.replace('failures="0"', 'failures="1"').replace('/>', '><failure message="mismatch"/></testcase>'),
            ):
                with self.subTest(report=report):
                    path.write_text(report)
                    with self.assertRaises((ValueError, KeyError)):
                        python_results(path)
            path.unlink()
            with self.assertRaises(OSError):
                python_results(path)
            run = Run(Path(temporary), {}, root=Path(temporary), suite="proj-gpu")
            run.outcome("native", "missing SDK")
            root = ET.parse(Path(temporary) / "merge.junit.xml").getroot()
            self.assertEqual(root.attrib["failures"], "1")
            self.assertEqual(root.find("testcase/failure").attrib["message"], "missing SDK")
            run.outcome("native")
            root = ET.parse(Path(temporary) / "merge.junit.xml").getroot()
            self.assertEqual(root.attrib["failures"], "0")


if __name__ == "__main__":
    unittest.main()
