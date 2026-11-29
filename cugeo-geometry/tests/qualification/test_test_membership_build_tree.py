# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/membership/build_tree.py ``stale`` on a real CMake/Ninja tree whose default build, ``all``, is a
phony edge with no inputs: its one executable is ``EXCLUDE_FROM_ALL`` and the tree's tests name it. Ninja 1.11
explains that edge as dirty beside ``ninja: no work to do.``; the tree is current only when no command would run
and every output a test names is built. Ninja 1.13 prints only the up-to-date line, so the cases that need the
phony line inject it through a stand-in ninja. The trees are configured with ``cmake -G Ninja``; ninja must be on PATH.

The Velox bridge cases exercise its reported Cargo input-freshness waiver while preserving archive, native
consumer, configuration, source-closure and output-discovery checks. A copy-if-different archive producer models
Cargo's always-run scheduling; the normal build still executes that producer.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from test_test_membership import CMAKE, CTEST, ROOT, TRUE, Fixture

sys.path.insert(0, str(ROOT / "tools"))
from membership import build_tree, ctest, tables  # noqa: E402

SUITE = tables.Suite("ctest-fixture", "ctest")
TREE = textwrap.dedent(f"""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture C)
    enable_testing()
    add_executable(fixture_excluded client.c)
    set_target_properties(fixture_excluded PROPERTIES EXCLUDE_FROM_ALL TRUE)
    add_test(NAME names_it COMMAND {TRUE} $<TARGET_FILE:fixture_excluded>)
    set_tests_properties(names_it PROPERTIES LABELS "tier:merge")
    """)
# A ninja that runs the real one except for a dry run, which prints $FIXTURE_DRY_RUN and exits $FIXTURE_DRY_EXIT,
# and, when $FIXTURE_QUERY is set, a query of `all`, which prints it and $FIXTURE_QUERY_ERR to stderr.
FAKE_NINJA = textwrap.dedent("""\
    import os
    import sys

    if "-n" in sys.argv:
        sys.stdout.write(os.environ["FIXTURE_DRY_RUN"])
        sys.exit(int(os.environ.get("FIXTURE_DRY_EXIT", "0")))
    if "query" in sys.argv and sys.argv[-1] == "all" and "FIXTURE_QUERY" in os.environ:
        sys.stdout.write(os.environ["FIXTURE_QUERY"])
        sys.stderr.write(os.environ.get("FIXTURE_QUERY_ERR", ""))
        sys.exit(0)
    os.execv({ninja!r}, [{ninja!r}, *sys.argv[1:]])
    """)
PHONY_ALL = "ninja explain: output all of phony edge with no inputs doesn't exist\n"
UP_TO_DATE = build_tree.NINJA_UP_TO_DATE + "\n"
QUERY_ALL = "all:\n  input: phony\n  outputs:\n"


class InputlessPhonyTests(unittest.TestCase):
    def setUp(self) -> None:
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work)
        self.source, self.tree = work / "source", work / "tree"
        self.source.mkdir()
        (self.source / "CMakeLists.txt").write_text(TREE)
        (self.source / "client.c").write_text("int main(void) { return 0; }\n")
        self.configure()
        self.ninja("fixture_excluded")

    def configure(self) -> None:
        done = subprocess.run([CMAKE, "-G", "Ninja", "-S", str(self.source), "-B", str(self.tree)],
                              capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def ninja(self, *arguments: str) -> str:
        done = subprocess.run(["ninja", "-C", str(self.tree), *arguments], capture_output=True, text=True,
                              check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def stale(self, suite: tables.Suite = SUITE) -> list[str]:
        return build_tree.stale(suite, self.tree, ctest.listing(self.source, suite, self.tree))

    def bridge(self, profile: str = "release") -> Path:
        directory = self.source / "cugeo-geometry-execution-c"
        directory.mkdir(exist_ok=True)
        (directory / "bridge.a").write_bytes(b"!<arch>\n")
        (directory / "build.cmake").write_text(textwrap.dedent(f"""\
            file(MAKE_DIRECTORY "${{CMAKE_CURRENT_BINARY_DIR}}/cargo/{profile}")
            file(COPY_FILE "${{CMAKE_CURRENT_LIST_DIR}}/bridge.a"
              "${{CMAKE_CURRENT_BINARY_DIR}}/cargo/{profile}/libcugeo_geometry_execution_c.a" ONLY_IF_DIFFERENT)
            file(APPEND "${{CMAKE_CURRENT_BINARY_DIR}}/build-runs" "built\n")
            """))
        (directory / "CMakeLists.txt").write_text(textwrap.dedent(f"""\
            set(archive "${{CMAKE_CURRENT_BINARY_DIR}}/cargo/{profile}/libcugeo_geometry_execution_c.a")
            add_custom_target(cugeo_geometry_execution_c_cargo
              COMMAND "${{CMAKE_COMMAND}}" -P "${{CMAKE_CURRENT_SOURCE_DIR}}/build.cmake"
              BYPRODUCTS "${{archive}}" VERBATIM)
            add_library(bridge STATIC IMPORTED GLOBAL)
            set_target_properties(bridge PROPERTIES IMPORTED_LOCATION "${{archive}}")
            add_dependencies(bridge cugeo_geometry_execution_c_cargo)
            """))
        (self.source / "unrelated.c").write_text("int unrelated(void) { return 42; }\n")
        (self.source / "CMakeLists.txt").write_text(TREE + textwrap.dedent("""\
            add_subdirectory(cugeo-geometry-execution-c)
            target_link_libraries(fixture_excluded PRIVATE bridge)
            add_executable(fixture_default client.c)
            target_link_libraries(fixture_default PRIVATE bridge)
            add_library(fixture_unrelated STATIC unrelated.c)
            add_library(fixture_preload SHARED EXCLUDE_FROM_ALL unrelated.c)
            set_tests_properties(names_it PROPERTIES ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:fixture_preload>")
            add_test(NAME executes_consumer COMMAND fixture_default)
            set_tests_properties(executes_consumer PROPERTIES LABELS "tier:merge")
            """))
        self.configure()
        self.ninja("all", "fixture_excluded", "fixture_preload")
        return self.tree / f"cugeo-geometry-execution-c/cargo/{profile}/libcugeo_geometry_execution_c.a"

    def fake_ninja(self) -> None:
        """Make the tree's CMAKE_MAKE_PROGRAM ``FAKE_NINJA``, keeping the cache's time so CMake would not
        regenerate."""
        fake = self.tree.parent / "fake-ninja"
        fake.write_text(f"#!{sys.executable}\n" + FAKE_NINJA.format(ninja=shutil.which("ninja")))
        fake.chmod(0o755)
        cache = self.tree / "CMakeCache.txt"
        stamp = cache.stat()
        text = cache.read_text()
        program = next(line for line in text.splitlines() if line.startswith("CMAKE_MAKE_PROGRAM:"))
        cache.write_text(text.replace(program, f"CMAKE_MAKE_PROGRAM:FILEPATH={fake}"))
        os.utime(cache, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    def test_a_completed_tree_whose_default_build_is_an_inputless_phony_edge_is_current(self) -> None:
        self.assertIn("no work to do", self.ninja("-n", "all", "fixture_excluded"))
        self.assertEqual(self.stale(), [])

    def test_a_dirty_source_a_missing_named_output_a_regeneration_or_a_build_still_to_run_fails(self) -> None:
        client, executable = self.source / "client.c", self.tree / "fixture_excluded"
        for name, change, expected in (
                ("dirty source", lambda: client.write_text("int main(void) { return 1; }\n"),
                 "ninja would still run: output CMakeFiles/fixture_excluded.dir/client.c.o older than most recent "
                 "input"),
                ("missing named output", executable.unlink,
                 "ninja would still run: output fixture_excluded doesn't exist"),
                ("regeneration", lambda: os.utime(self.source / "CMakeLists.txt"),
                 "; CMake would regenerate"),
                ("default build", lambda: ((self.source / "CMakeLists.txt").write_text(
                    TREE + "add_executable(fixture_default client.c)\n"), self.configure()),
                 "ninja would still run: deps for 'fixture_default' are missing")):
            with self.subTest(change=name):
                change()
                reasons = self.stale()
                self.assertTrue(any(expected in reason for reason in reasons), reasons)
                self.ninja("all", "fixture_excluded")
                self.assertEqual(self.stale(), [])

    def test_a_dry_run_outside_the_recognized_no_work_lines_is_unreadable(self) -> None:
        self.fake_ninja()
        for name, query in (("real query", {}), ("query with a consumer", {"FIXTURE_QUERY": QUERY_ALL + "    c\n"})):
            with self.subTest(accepted=name), mock.patch.dict(os.environ, {"FIXTURE_DRY_RUN": PHONY_ALL + UP_TO_DATE,
                                                                           **query}):
                self.assertEqual(self.stale(), [])
        for name, output, code in (
                ("no output", "", 0),
                ("no up-to-date line", PHONY_ALL, 0),
                ("another explanation", PHONY_ALL + "ninja explain: something else\n" + UP_TO_DATE, 0),
                ("a phony line with trailing text", PHONY_ALL.rstrip("\n") + " garbage\n" + UP_TO_DATE, 0),
                ("an edge with a command", "ninja explain: output CMakeFiles/fixture_excluded.dir/client.c.o of "
                 "phony edge with no inputs doesn't exist\n" + UP_TO_DATE, 0),
                ("an unknown edge", "ninja explain: output missing of phony edge with no inputs doesn't exist\n"
                 + UP_TO_DATE, 0),
                ("a failure", PHONY_ALL + UP_TO_DATE, 1)):
            with self.subTest(dry_run=name), mock.patch.dict(os.environ, {"FIXTURE_DRY_RUN": output,
                                                                          "FIXTURE_DRY_EXIT": str(code)}):
                with self.assertRaisesRegex(tables.Unreadable, "unrecognized ninja -n"):
                    self.stale()
        for name, query, error in (
                ("trailing text", QUERY_ALL + "unexpected garbage\n", ""),
                ("a diagnostic", QUERY_ALL, "ninja: warning: unexpected\n"),
                ("an input", "all:\n  input: phony\n    fixture_excluded\n  outputs:\n", "")):
            with self.subTest(query=name), mock.patch.dict(os.environ, {"FIXTURE_DRY_RUN": PHONY_ALL + UP_TO_DATE,
                                                                        "FIXTURE_QUERY": query,
                                                                        "FIXTURE_QUERY_ERR": error}):
                with self.assertRaisesRegex(tables.Unreadable, "unrecognized ninja -n"):
                    self.stale()

    def test_an_inputless_phony_output_a_test_names_is_unreadable(self) -> None:
        (self.source / "CMakeLists.txt").write_text(TREE + textwrap.dedent(f"""\
            add_test(NAME names_all COMMAND {TRUE} "${{CMAKE_BINARY_DIR}}/all")
            set_tests_properties(names_all PROPERTIES LABELS "tier:merge")
            """))
        self.configure()
        self.fake_ninja()
        with mock.patch.dict(os.environ, {"FIXTURE_DRY_RUN": PHONY_ALL + UP_TO_DATE}):
            with self.assertRaisesRegex(tables.Unreadable, "unrecognized ninja -n"):
                self.stale()

    def test_a_tree_that_registers_no_test_is_unreadable(self) -> None:
        (self.source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.28)\nproject(fixture NONE)\nenable_testing()\n")
        self.configure()
        self.ninja()
        with self.assertRaisesRegex(tables.Unreadable, "registers no test"):
            self.stale()

    def test_velox_bridge_scheduling_is_reported_as_waived_and_consumers_still_run(self) -> None:
        suite = tables.Suite("ctest-cugeo-geometry-velox", "ctest")
        for profile in ("release", "debug"):
            with self.subTest(profile=profile):
                archive = self.bridge(profile)
                manifest = (self.tree / "build.ninja").read_bytes()
                with contextlib.redirect_stdout(io.StringIO()) as report:
                    self.assertEqual(self.stale(suite), [])
                self.assertIn("WAIVED", report.getvalue())
                self.assertIn(suite.name, report.getvalue())
                self.assertIn(str(archive), report.getvalue())
                self.assertEqual((self.tree / "build.ninja").read_bytes(), manifest)
                runs = self.tree / "cugeo-geometry-execution-c/build-runs"
                before = runs.read_text()
                self.ninja("all", "fixture_excluded")
                self.assertEqual(runs.read_text(), before + "built\n")
                done = subprocess.run([CTEST, "--test-dir", str(self.tree),
                                       "--no-tests=error", "--output-on-failure"],
                                      capture_output=True, text=True, check=False)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn("executes_consumer", done.stdout)

    def test_velox_bridge_waiver_keeps_output_source_and_configuration_checks(self) -> None:
        suite = tables.Suite("ctest-cugeo-geometry-velox", "ctest")
        archive = self.bridge()
        for name, change, cause in (
                ("missing archive", archive.unlink, archive.name),
                ("missing excluded consumer", (self.tree / "fixture_excluded").unlink, "fixture_excluded"),
                ("missing preload", (self.tree / "libfixture_preload.so").unlink, "libfixture_preload.so"),
                ("stale native source", lambda: (self.source / "client.c").write_text(
                    "int main(void) { return 0; } /* changed */\n"), "client.c"),
                ("unrelated native source", lambda: (self.source / "unrelated.c").write_text(
                    "int unrelated(void) { return 7; }\n"), "unrelated.c"),
                ("archive newer than consumers", lambda: archive.write_bytes(archive.read_bytes()), archive.name),
                ("CMake regeneration", lambda: (self.source / "CMakeLists.txt").write_text(
                    (self.source / "CMakeLists.txt").read_text() + "\n"), "CMake would regenerate")):
            with self.subTest(change=name):
                change()
                try:
                    reasons = self.stale(suite)
                    self.assertTrue(reasons)
                    self.assertTrue(any(cause in reason for reason in reasons), reasons)
                finally:
                    self.ninja("all", "fixture_excluded", "fixture_preload")
                self.assertEqual(self.stale(suite), [])

    def test_bridge_waiver_is_limited_to_the_velox_suite_and_known_inputless_edge(self) -> None:
        self.bridge()
        self.assertTrue(self.stale())
        source = self.source / "cugeo-geometry-execution-c/CMakeLists.txt"
        source.write_text(source.read_text().replace('BYPRODUCTS "${archive}"',
                          'DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/bridge.a" BYPRODUCTS "${archive}"'))
        self.configure()
        self.ninja("all", "fixture_excluded", "fixture_preload")
        self.assertTrue(self.stale(tables.Suite("ctest-cugeo-geometry-velox", "ctest")))

    def test_velox_bridge_waiver_keeps_source_closure_and_unknown_output_refusals(self) -> None:
        suite = tables.Suite("ctest-cugeo-geometry-velox", "ctest")
        self.bridge()
        (self.source / "cmake").mkdir()
        (self.source / "cmake/SourceClosureIdentity.cmake").write_text("")
        guard = self.tree / "VerifySourceClosure.cmake"
        guard.write_text('message(FATAL_ERROR "source closure mismatch")\n')
        self.assertTrue(any("source closure" in reason for reason in self.stale(suite)))
        guard.unlink()
        with self.assertRaises(tables.Unreadable):
            self.stale(suite)
        (self.source / "cmake/SourceClosureIdentity.cmake").unlink()
        self.fake_ninja()
        with mock.patch.dict(os.environ, {"FIXTURE_DRY_RUN": "unrecognized\n"}):
            with self.assertRaises(tables.Unreadable):
                self.stale(suite)

    def test_preflight_reports_the_bridge_waiver_and_still_rejects_another_native_tree(self) -> None:
        self.bridge()
        fixture = Fixture(self)
        shutil.copytree(self.source, fixture.root / "backends/velox", dirs_exist_ok=True)
        fixture.configure("ctest-cugeo-geometry-velox")
        fixture.build_tree("ctest-cugeo-geometry-velox")
        self.assertEqual(subprocess.run(["ninja", "-C", str(fixture.tree("ctest-cugeo-geometry-velox")),
                                         "fixture_excluded", "fixture_preload"], capture_output=True).returncode, 0)
        done = fixture.preflight()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("WAIVED ctest-cugeo-geometry-velox", done.stdout)
        fixture.edit("backends/cuda/client.c", "return 0;", "return 1;")
        done = fixture.preflight()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("ctest-cugeo-geometry-cuda", done.stdout)
        self.assertIn("client.c", done.stdout)


if __name__ == "__main__":
    unittest.main()
