# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the test-tier scheme: tools/tiers.py, the CMake tier labels and the live tests' tier clauses."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import live_tests  # noqa: E402
import tiers  # noqa: E402

CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"


class TierSelectionTests(unittest.TestCase):
    def test_each_tier_runs_itself_and_the_tiers_before_it(self) -> None:
        self.assertTrue(tiers.runs("merge", "merge"))
        self.assertFalse(tiers.runs("nightly", "merge"))
        self.assertTrue(tiers.runs("merge", "nightly"))
        self.assertTrue(tiers.runs("nightly", "nightly"))
        self.assertFalse(tiers.runs("on-demand", "nightly"))
        self.assertTrue(all(tiers.runs(t, "on-demand") for t in tiers.TIERS))

    def test_unknown_tiers_are_errors(self) -> None:
        with self.assertRaises(ValueError):
            tiers.runs("weekly", "merge")
        with mock.patch.dict(os.environ, {tiers.ENVIRONMENT: "weekly"}), self.assertRaises(ValueError):
            tiers.selected()

    def test_the_environment_selects_the_run(self) -> None:
        with mock.patch.dict(os.environ, {tiers.ENVIRONMENT: ""}):
            self.assertEqual(tiers.selected(), "merge")
        with mock.patch.dict(os.environ, {tiers.ENVIRONMENT: "nightly"}):
            self.assertTrue(tiers.runs("nightly"))

    def test_ctest_regex_matches_exactly_the_selected_labels(self) -> None:
        pattern = re.compile(tiers.ctest_label_regex("nightly"))
        self.assertTrue(pattern.search("tier:merge"))
        self.assertTrue(pattern.search("tier:nightly"))
        self.assertFalse(pattern.search("tier:on-demand"))
        self.assertFalse(pattern.search("gpu"))

    def test_the_decorator_skips_outside_its_tier(self) -> None:
        with mock.patch.dict(os.environ, {tiers.ENVIRONMENT: "merge"}):
            @tiers.tier("nightly")
            class Nightly(unittest.TestCase):
                def test(self) -> None:
                    pass
        result = unittest.TestResult()
        Nightly("test").run(result)
        self.assertEqual(len(result.skipped), 1)
        self.assertIn("tier nightly", result.skipped[0][1])


class CMakeTierLabelTests(unittest.TestCase):
    def configure(self, sub_labels: str, nested_call: bool = False) -> tuple[subprocess.CompletedProcess, Path]:
        """Configure a tree of `plain` (undeclared), `labelled` (nightly) and `nested` (`sub_labels`, in a
        subdirectory), tiered twice from the root; `nested_call` has the subdirectory tier itself first, as
        cugeo-geometry-cudf's installed-client does."""
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work)
        source = work / "src"
        (source / "sub").mkdir(parents=True)
        (source / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.28)
project(tiers NONE)
enable_testing()
add_test(NAME plain COMMAND {CMAKE} -E true)
add_test(NAME labelled COMMAND {CMAKE} -E true)
set_tests_properties(labelled PROPERTIES LABELS "gpu;tier:nightly")
add_subdirectory(sub)
include("{ROOT}/backends/cuda/cmake/TestTiers.cmake")
spatial_assign_test_tiers("${{CMAKE_CURRENT_SOURCE_DIR}}")
spatial_assign_test_tiers("${{CMAKE_CURRENT_SOURCE_DIR}}")
""")
        nested = (f'include("{ROOT}/backends/cuda/cmake/TestTiers.cmake")\n'
                  'spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")\n') if nested_call else ""
        (source / "sub" / "CMakeLists.txt").write_text(f"""add_test(NAME nested COMMAND {CMAKE} -E true)
set_tests_properties(nested PROPERTIES LABELS "{sub_labels}")
{nested}""")
        build = work / "build"
        done = subprocess.run([CMAKE, "-S", str(source), "-B", str(build)], capture_output=True, text=True)
        return done, build

    def selected(self, build: Path, tier: str) -> set[str]:
        listed = subprocess.run([CTEST, "--test-dir", str(build), "-N", "-L", tiers.ctest_label_regex(tier)],
                                capture_output=True, text=True, check=True).stdout
        return set(re.findall(r"Test +#\d+: (\S+)", listed))

    def test_untiered_tests_join_merge_in_every_directory(self) -> None:
        done, build = self.configure("host")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.selected(build, "merge"), {"plain", "nested"})
        self.assertEqual(self.selected(build, "nightly"), {"plain", "nested", "labelled"})
        labels = subprocess.run([CTEST, "--test-dir", str(build), "-N", "--print-labels"],
                                capture_output=True, text=True, check=True).stdout
        self.assertIn("host", labels)

    def test_two_tier_labels_fail_the_configure(self) -> None:
        done, _ = self.configure("tier:nightly;tier:on-demand")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("more than one tier label", done.stderr)

    def test_a_declared_merge_tier_fails_the_configure(self) -> None:
        """Merge is the default, so no test declares it."""
        done, _ = self.configure("gpu;tier:merge")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("declares tier:merge", done.stderr)

    def test_a_declared_tier_stays_through_a_nested_and_a_repeated_call(self) -> None:
        for nested_call in (False, True):
            with self.subTest(nested_call=nested_call):
                done, build = self.configure("host;tier:nightly", nested_call=nested_call)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(self.selected(build, "merge"), {"plain"})
                self.assertEqual(self.selected(build, "nightly"), {"plain", "nested", "labelled"})

    def test_extra_arguments_fail_the_configure(self) -> None:
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work)
        (work / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.28)
project(tiers NONE)
include("{ROOT}/backends/cuda/cmake/TestTiers.cmake")
spatial_assign_test_tiers("${{CMAKE_CURRENT_SOURCE_DIR}}" MANIFEST tiers.txt)
""")
        done = subprocess.run([CMAKE, "-S", str(work), "-B", str(work / "build")], capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("unexpected arguments MANIFEST;tiers.txt", done.stderr)

    def test_an_unknown_tier_fails_the_configure(self) -> None:
        done, _ = self.configure("tier:weekly")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("unknown tier label", done.stderr)

    def test_a_tier_label_in_a_generator_expression_fails_the_configure(self) -> None:
        done, _ = self.configure("$<1:tier:weekly>")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("tier label in a generator expression", done.stderr)


class LiveTestTierTests(unittest.TestCase):
    def test_an_ignore_reason_s_tier_clause_gives_the_tier_and_merge_is_the_default(self) -> None:
        for reason, tier in (("live: needs CUGEO_GEOMETRY_CUDF_LIBRARY", "merge"),
                             ("live: needs X; tier:nightly", "nightly"),
                             ("live: needs X; tier:on-demand (about 8 GiB); run tools/live_tests.py", "on-demand"),
                             ("tier:nightly", "nightly")):
            with self.subTest(reason=reason):
                self.assertEqual(live_tests.reason_tier(reason), tier)

    def test_an_unknown_tier_or_two_clauses_are_refused(self) -> None:
        for reason in ("live: needs X; tier:weekly", "live: tier:nightly; tier:on-demand", "live; tier:"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                live_tests.reason_tier(reason)

    def test_every_live_test_s_tier_is_known(self) -> None:
        for name, reason in live_tests.ignore_reasons().items():
            if reason.startswith("live:"):
                self.assertIn(live_tests.reason_tier(reason), tiers.TIERS, name)
        self.assertEqual({tier for _, tier in live_tests.DIFFERENTIAL_SCALES.values()} - set(tiers.TIERS), set())

    def test_every_live_parity_test_has_a_live_ignore_reason(self) -> None:
        reasons = live_tests.ignore_reasons()
        tests = ROOT / "crates/execution/tests/cugeo_geometry_cudf_native_parity"
        binary = tests / "main.rs"
        sources = [binary, *(tests / name for name in re.findall(r'include!\("([^"]+)"\)', binary.read_text()))]
        names = set()
        for path in sources:
            names |= set(re.findall(r'#\[ignore = "live:[^"]*"\]\s*(?:#\[[^\]]*\]\s*)*fn (\w+)', path.read_text()))
        self.assertTrue(names)
        self.assertTrue(all(reasons[name].startswith("live:") for name in names))


class LiveDifferentialTests(unittest.TestCase):
    """live_tests.py's forced-generic differential: the run.py command it builds and how it reports."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        (root / "data" / "sf0.1" / "trip").mkdir(parents=True)
        self.logs = root / "logs"
        self.logs.mkdir()
        self.args = argparse.Namespace(sf1=root / "data" / "sf1", differential_timeout=7, case_timeout=3,
                                       refs=root / "refs", gpu_lock=None, memory_max="48G")
        self.commands: list[list[str]] = []

    def differential(self, returncode: int = 0, geometry_query: str | None = "/bin/cugeo-geometry-query",
                     scale: str = "sf0.1") -> tuple[str, str, str]:
        def fake_run(command, **kwargs):
            self.commands.append(command)
            return subprocess.CompletedProcess(command, returncode)
        with mock.patch.object(live_tests.subprocess, "run", side_effect=fake_run), \
                mock.patch("builtins.print"):
            return live_tests.differential("forced_generic_differential::sf0.1", scale, geometry_query, {},
                                           self.args, self.logs, "nightly")

    def test_the_differential_grades_against_the_shared_references_in_the_run_tier(self) -> None:
        self.assertEqual(self.differential()[0], "PASS")
        command = self.commands[0]
        run_py = command.index(str(live_tests.ROOT / "tools/spatialbench_generalization/run.py"))
        self.assertEqual(command[run_py + 1:], [
            "differential", "--scale", "sf0.1", "--out", str(self.logs / "forced_generic_differential.sf0.1"),
            "--timeout", "3", "--refs", str(self.args.refs.resolve()), "--tier", "nightly"])

    def test_without_a_reference_cache_the_log_directory_holds_it(self) -> None:
        self.args.refs = None
        self.differential()
        self.assertEqual(self.commands[0][self.commands[0].index("--refs") + 1], str(self.logs / "refs"))

    def test_a_failed_run_missing_data_or_missing_binary_does_not_pass(self) -> None:
        self.assertEqual(self.differential(returncode=1)[0], "FAIL")
        self.assertEqual(self.differential(geometry_query=None)[0], "FAIL")
        self.assertEqual(self.differential(scale="sf10")[0], "SKIP")
        self.assertEqual(len(self.commands), 1)


if __name__ == "__main__":
    unittest.main()
