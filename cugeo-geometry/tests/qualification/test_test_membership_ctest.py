# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/test_membership.py on the cargo tests a ctest runner command selects: an ``#[ignore]`` cargo test
counts as run when a ctest entry whose runner ``--list-selectors`` names it ran in the gate.

Fixture, its constants and ROOT come from test_test_membership.py.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from test_test_membership import CTEST, PLAIN_TREE, ROOT, TRUE, Fixture

PARITY = "crates/execution/test/cugeo_geometry_cudf_native_parity"
RUNNER = "backends/cudf/tests/run_rust_public_dso_test.py"
RUNNER_SOURCE = textwrap.dedent("""\
    import sys

    selected = ["ignored_one"] if "--mode-a" in sys.argv else ["other"]
    if "--list-selectors" in sys.argv:
        print("\\n".join(selected))
    else:
        print("ran", selected)
    """)
CUDF_TREE = PLAIN_TREE.format(name="cudf_ok") + textwrap.dedent("""\
    add_test(NAME selects_other COMMAND "{python}" "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/run_rust_public_dso_test.py"
             --mode-b)
    set_tests_properties(selects_other PROPERTIES LABELS "tier:merge")
    """).format(python=sys.executable)
SELECTS_IGNORED = textwrap.dedent("""\
    add_test(NAME selects_ignored COMMAND "{python}"
             "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/run_rust_public_dso_test.py" --mode-a {options})
    set_tests_properties(selects_ignored PROPERTIES LABELS "{label}" {properties})
    """)
FAILING_RUNNER = textwrap.dedent("""\
    import sys

    if "--list-selectors" in sys.argv:
        print("ignored_one")
    else:
        print("FAILED ignored_one")
        sys.exit(1)
    """)
ENVIRONMENT_RUNNER = textwrap.dedent("""\
    import os
    import sys

    if "--list-selectors" in sys.argv:
        if "--mode-env" not in sys.argv:
            print("other")
        elif os.path.isfile("CTestTestfile.cmake") and os.environ.get("CTEST_INTERACTIVE_DEBUG_MODE") == "1":
            print(os.environ.get("FIXTURE_SELECT", "other"))
        else:
            print("ignored_one")
    """)
UNRUN = f"cargo-test: {PARITY}::ignored_one: #[ignore] and run by no live test or ctest entry"


def selects_ignored(properties: str = "", options: str = "", label: str = "tier:merge") -> str:
    return SELECTS_IGNORED.format(python=sys.executable, properties=properties, options=options, label=label)


class PublicDsoSelectorTests(unittest.TestCase):
    """Compiler-free checks of the real public runner's selection interface; tier: every merge."""

    def select(self, *options: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(ROOT / RUNNER), "--root", str(ROOT),
                               "--test-support", str(ROOT / "unused-selection-only.so"),
                               "--list-selectors", *options], capture_output=True, text=True)

    def modes(self) -> list[str]:
        tree = ast.parse((ROOT / RUNNER).read_text())
        return [call.args[0].value for call in ast.walk(tree)
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "mode"
                and call.func.attr == "add_argument"]

    def test_flatgeobuf_selects_one_defined_rust_test(self) -> None:
        done = self.select("--flatgeobuf-only")
        name = "native_live_flatgeobuf_crs_binding"
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines(), [f"flatgeobuf_public::{name}"])
        source = (ROOT / "crates/execution/tests/cugeo_geometry_cudf_native_parity/flatgeobuf_public.rs").read_text()
        defined = re.findall(r"(?m)^#\[test\]\n(?:#\[[^\n]+\]\n)*fn (\w+)\(", source)
        self.assertEqual(defined.count(name), 1)

    def test_flatgeobuf_rejects_every_other_mode(self) -> None:
        for mode in self.modes():
            if mode == "--flatgeobuf-only":
                continue
            with self.subTest(mode=mode):
                done = self.select("--flatgeobuf-only", mode)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertEqual(done.stdout, "")
                self.assertIn("not allowed with argument", done.stderr)

    def test_every_mode_lists_a_nonempty_unique_selection(self) -> None:
        for options in ([], *([mode] for mode in self.modes())):
            with self.subTest(options=options):
                done = self.select(*options)
                self.assertEqual(done.returncode, 0, done.stderr)
                selected = done.stdout.splitlines()
                self.assertTrue(selected)
                self.assertEqual(len(selected), len(set(selected)))


class CtestSelectionTests(unittest.TestCase):
    """An #[ignore] cargo test passes when a ctest entry that ran selects it, as its runner's --list-selectors
    reports for that command line; a name the runner merely contains does not count."""

    def setUp(self) -> None:
        self.fixture = Fixture(self)
        self.fixture.write(RUNNER, RUNNER_SOURCE)
        self.fixture.write("crates/execution/Cargo.toml", "[package]\nname = 'cugeo-geometry-execution'\n")
        self.fixture.cargo_results.append((self.fixture.root / "crates/execution", "test",
                                           "cugeo_geometry_cudf_native_parity", {"ignored_one": "ignored",
                                                                          "other": "ignored"}))
        self.tree = self.fixture.tree("ctest-cugeo-geometry-cudf")

    def configure(self, text: str) -> None:
        self.fixture.write("backends/cudf/CMakeLists.txt", CUDF_TREE + text)
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cudf")

    def check(self) -> subprocess.CompletedProcess:
        self.fixture.run_gate()
        return self.fixture.check()

    def refused(self, expected: str) -> None:
        done = self.check()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn(f"ctest-cugeo-geometry-cudf: no usable run record: ctest-cugeo-geometry-cudf: {expected}", done.stdout)

    def test_a_test_only_another_mode_selects_fails(self) -> None:
        self.configure("")
        done = self.check()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn(UNRUN, done.stdout)
        self.assertNotIn(f"{PARITY}::other:", done.stdout)

    def test_a_mode_that_selects_it_passes_when_it_ran_or_its_tier_is_not_run(self) -> None:
        for label in ("tier:merge", "tier:nightly"):
            with self.subTest(label=label):
                self.configure(selects_ignored(label=label))
                done = self.check()
                self.assertEqual(done.returncode, 0, done.stdout)

    def test_a_selecting_entry_that_did_not_run_does_not_count(self) -> None:
        self.fixture.declare("ctest-cugeo-geometry-cudf", "selects_ignored", "its input may be absent")
        self.configure(selects_ignored(f'REQUIRED_FILES "{self.fixture.work}/absent"'))
        done = self.check()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("SKIP ctest-cugeo-geometry-cudf: selects_ignored:", done.stdout)
        self.assertIn(UNRUN, done.stdout)
        self.configure(selects_ignored())
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout)

    def test_a_runner_that_cannot_list_its_selection_is_unreadable(self) -> None:
        self.configure("")
        cases = {"print('ran everything')\n": "selects_other: --list-selectors printed a line that is no test name",
                 "": "selects_other: --list-selectors listed nothing (exit 0)",
                 "import sys\nsys.exit(3)\n": "selects_other: --list-selectors listed nothing (exit 3)"}
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.fixture.write(RUNNER, source)
                self.refused(expected)

    def ctest_selection(self) -> list[str]:
        """The selection the runner of selects_ignored prints when the ctest on PATH runs it."""
        done = subprocess.run([CTEST, "--test-dir", str(self.tree), "-V", "-R", "^selects_ignored$"],
                              capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return re.findall(r"^\d+: (\w+)$", done.stdout, re.M)

    def environment_entry(self, properties: str, options: str = "") -> str:
        """selects_ignored with a runner command that carries --list-selectors, so ctest's run of it prints the
        selection ctest gives it."""
        self.fixture.write(RUNNER, ENVIRONMENT_RUNNER)
        return selects_ignored(properties, f"--mode-env --list-selectors {options}")

    def test_the_runner_runs_where_and_with_the_environment_ctest_gives_it(self) -> None:
        """Each case gives a selection that differs from the runner's selection in the project root with the
        gate's environment (FIXTURE_SELECT=ignored_one in two of them); the gate credits the selection ctest
        gives, so the first three fail."""
        inherited = {"FIXTURE_SELECT": "ignored_one"}
        cases = {"in the test directory": ("", "", {}, "other", 1),
                 "ENVIRONMENT sets": ('ENVIRONMENT "FIXTURE_SELECT=other"', "", inherited, "other", 1),
                 "ENVIRONMENT unsets": ('ENVIRONMENT "FIXTURE_SELECT"', "", inherited, "other", 1),
                 "ENVIRONMENT selects": ('ENVIRONMENT "FIXTURE_SELECT=ignored_one"', "", {}, "ignored_one", 0),
                 "WORKING_DIRECTORY": ('WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"', "", {}, "ignored_one", 0)}
        self.assertNotIn("FIXTURE_SELECT", os.environ)
        for case, (properties, options, environment, selection, exit_code) in cases.items():
            with self.subTest(case=case), mock.patch.dict(os.environ, environment):
                self.configure(self.environment_entry(properties, options))
                self.assertEqual(self.ctest_selection(), [selection])
                done = self.check()
                self.assertEqual(done.returncode, exit_code, done.stdout)
                self.assertEqual(UNRUN in done.stdout, exit_code == 1, done.stdout)

    def test_a_property_that_changes_how_ctest_runs_the_runner_is_unreadable(self) -> None:
        """ENVIRONMENT_MODIFICATION gives a selection under ctest that differs from the one with ENVIRONMENT
        applied; RESOURCE_GROUPS changes the environment under a resource specification. Each is refused rather
        than modelled."""
        cases = {"ENVIRONMENT_MODIFICATION": ('ENVIRONMENT "FIXTURE_SELECT=ignored_one" ENVIRONMENT_MODIFICATION '
                                              '"FIXTURE_SELECT=set:other"', ["other"]),
                 "RESOURCE_GROUPS": ('RESOURCE_GROUPS "fixture:1"', ["other"])}
        for name, (properties, selection) in cases.items():
            with self.subTest(property=name):
                self.configure(self.environment_entry(properties))
                self.assertEqual(self.ctest_selection(), selection)
                self.refused(f"selects_ignored: sets {name}, which may change how ctest runs or grades its "
                             "runner; only ENVIRONMENT is modelled")

    def test_a_property_that_changes_how_ctest_grades_the_runner_is_unreadable(self) -> None:
        """The runner selects ignored_one and fails it. Under the first five properties the ctest on PATH reports
        no failure, so crediting the selection would hide the failure; the other two change the grade on output.
        Each is refused rather than credited."""
        self.fixture.write(RUNNER, FAILING_RUNNER)

        def ctest() -> int:
            return subprocess.run([CTEST, "--test-dir", str(self.tree), "-R", "^selects_ignored$"],
                                  capture_output=True, check=False).returncode

        self.configure(selects_ignored())
        self.assertNotEqual(ctest(), 0)
        hiding = {"WILL_FAIL": "WILL_FAIL TRUE", "PASS_REGULAR_EXPRESSION": 'PASS_REGULAR_EXPRESSION "FAILED"',
                  "SKIP_RETURN_CODE": "SKIP_RETURN_CODE 1", "SKIP_REGULAR_EXPRESSION": 'SKIP_REGULAR_EXPRESSION '
                  '"FAILED"', "DISABLED": "DISABLED TRUE"}
        grading = {"FAIL_REGULAR_EXPRESSION": 'FAIL_REGULAR_EXPRESSION "never printed"',
                   "TIMEOUT_AFTER_MATCH": 'TIMEOUT_AFTER_MATCH "1;FAILED"'}
        for name, properties in {**hiding, **grading}.items():
            with self.subTest(property=name):
                self.configure(selects_ignored(properties))
                if name in hiding:
                    self.assertEqual(ctest(), 0)
                self.refused(f"selects_ignored: sets {name}, which may change how ctest runs or grades its "
                             "runner; only ENVIRONMENT is modelled")

    def test_a_runner_entry_with_cmake_build_dependencies_is_read(self) -> None:
        """CMake 4.5 records the targets a test's command names in the test property _CMAKE_TEST_BUILD_DEPENDS,
        which only ctest --out-of-date reads; the gate credits the selection of a runner entry that carries it.
        Skipped under a ctest that does not list the property in --show-only=json-v1, as ctest 3.28 does not."""
        self.configure(selects_ignored('_CMAKE_TEST_BUILD_DEPENDS "fixture_target"'))
        listing = subprocess.run([CTEST, "--test-dir", str(self.tree), "--show-only=json-v1"], capture_output=True,
                                 text=True, check=True)
        if "_CMAKE_TEST_BUILD_DEPENDS" not in listing.stdout:
            self.skipTest("the ctest on PATH lists no _CMAKE_TEST_BUILD_DEPENDS property")
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_runner_entry_tiered_by_the_tier_helper_is_read(self) -> None:
        """cugeo-geometry-cudf's tree tiers its undeclared entries with backends/cuda/cmake/TestTiers.cmake,
        which records the tier it added in the test property SPATIAL_TEST_TIER; the gate credits the selection of
        a runner entry it tiered, as the merge tier ran it. ctest 4 lists the property in --show-only=json-v1 and
        ctest 3.28 does not, so the tree writes it at configure time."""
        tiers_file = "backends/cuda/cmake/TestTiers.cmake"
        self.fixture.write(tiers_file, (ROOT / tiers_file).read_text())
        tree = textwrap.dedent(f"""\
            cmake_minimum_required(VERSION 3.28)
            project(fixture NONE)
            enable_testing()
            add_test(NAME cudf_ok COMMAND {TRUE})
            add_test(NAME selects_other COMMAND "{sys.executable}"
                     "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/run_rust_public_dso_test.py" --mode-b)
            """) + selects_ignored(label="gpu") + textwrap.dedent("""\
            include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/TestTiers.cmake")
            spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")
            get_test_property(selects_ignored SPATIAL_TEST_TIER _tier)
            file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/selects_ignored.tier" "${_tier}")
            """)
        self.fixture.write("backends/cudf/CMakeLists.txt", tree)
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cudf")
        self.assertEqual((self.tree / "selects_ignored.tier").read_text(), "tier:merge")
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_trees_reached_through_symlinks_read_as_the_directories_they_reach(self) -> None:
        """ctest 3.28 reports the physical working directory of a tree reached through a symlink and ctest 4 the
        path through the symlink; check accepts both."""
        self.configure(self.environment_entry('ENVIRONMENT "FIXTURE_SELECT=ignored_one"'))
        self.fixture.run_gate()
        link = self.fixture.work / "linked-build"
        link.mkdir()
        for tree in self.fixture.build.iterdir():
            (link / tree.name).symlink_to(tree, target_is_directory=True)
        subprocess.run([CTEST, "--test-dir", str(link / self.tree.name), "--output-junit",
                        str(self.fixture.logs / "ctest-cugeo-geometry-cudf.junit.xml")], capture_output=True, check=False)
        done = self.fixture.tool("check", "--tier", "merge", str(link), str(self.fixture.logs))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
