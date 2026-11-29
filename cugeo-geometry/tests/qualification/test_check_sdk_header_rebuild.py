# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/check_sdk_header_rebuild.sh against a stand-in build_native.sh and ninja: it builds with the prefix's test
configuration and cugeo-proj selection, reads each dependency line whole, and fails when a command fails, when it finds no dependent or when
the object it touched was not rebuilt, instead of passing. The full check, on a native build, is the on-demand
test_sdk_header_rebuild."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

BUILD_NATIVE = """#!/usr/bin/env bash
repo=$(cd "$(dirname "$0")/.." && pwd)
printf '%s\\n' "$*" >>"$repo/tools/calls"
[ -z "${FAKE_BUILD_FAILS:-}" ] || exit 1
if [ -z "${FAKE_REBUILDS:-}" ]; then exit 0; fi
while [ $# -gt 0 ] && [ "$1" != --prefix ]; do shift; done
prefix=$2
for step; do
  case $step in
    sdk) installed=$prefix/cugeo-geometry-cuda-sdk/include/cugeo/geometry/cuda/api.hpp
         cmp -s "$repo/backends/cuda/include/cugeo/geometry/cuda/api.hpp" "$installed" ||
           cp "$repo/backends/cuda/include/cugeo/geometry/cuda/api.hpp" "$installed" ;;
    cudf) touch "$prefix/cugeo-geometry-cudf-build/CMakeFiles/runtime.dir/src/arrow_table_import.cpp.o" ;;
  esac
done
"""
NINJA = """#!/usr/bin/env bash
case "$*" in
  *"-t deps"*) [ -z "${FAKE_DEPS_FAIL:-}" ] || exit 1; cat "$FAKE_DEPS" ;;
  *"-d explain"*) [ -z "${FAKE_EXPLAIN:-}" ] || printf '%s\\n' "$FAKE_EXPLAIN" ;;
esac
"""
GREP = """#!/bin/bash
case " $* " in *"$FAKE_GREP_FAILS"*) [ -z "$FAKE_GREP_FAILS" ] || exit 2 ;; esac
exec /usr/bin/grep "$@"
"""
CONSUMER = "CMakeFiles/runtime.dir/src/arrow_table_import.cpp.o: #deps 1, deps mtime 1 (VALID)\n"


class CheckTest(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.repo = self.work / "repo"
        for name, text in (("tools/build_native.sh", BUILD_NATIVE), ("backends/cuda/include/cugeo/geometry/cuda/api.hpp", ""),
                           ("backends/cuda/src/runtime/query.cu", ""),
                           ("backends/cudf/src/arrow_table_import.cpp", "")):
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.repo / "tools/build_native.sh").chmod(0o755)
        shutil.copy(ROOT / "tools/check_sdk_header_rebuild.sh", self.repo / "tools")
        self.prefix = self.work / "pre fix"
        (self.prefix / "env/bin").mkdir(parents=True)
        ninja = self.prefix / "env/bin/ninja"
        ninja.write_text(NINJA)
        ninja.chmod(0o755)
        (self.prefix / "cugeo-geometry-cudf-build/CMakeFiles/runtime.dir/src").mkdir(parents=True)
        (self.prefix / "cugeo-geometry-cuda-sdk/include/cugeo/geometry/cuda").mkdir(parents=True)
        (self.prefix / "cugeo-geometry-cuda-sdk/include/cugeo/geometry/cuda/api.hpp").write_text("")
        self.shim = self.work / "shim"
        self.shim.mkdir()
        (self.shim / "grep").write_text(GREP)
        (self.shim / "grep").chmod(0o755)
        self.cache("ON")
        self.projection(f"CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=ON\n"
                        f"cugeo_proj_DIR:PATH={self.prefix}/cugeo-proj/lib/cmake/cugeo_proj\n")
        self.deps = self.work / "deps"
        self.deps.write_text(CONSUMER + f"    {self.prefix}/cugeo-geometry-cuda-sdk/include/cugeo/geometry/cuda/api.hpp\n")

    def cache(self, tests: str) -> None:
        (self.prefix / "cugeo-geometry-cuda-build").mkdir(exist_ok=True)
        (self.prefix / "cugeo-geometry-cuda-build/CMakeCache.txt").write_text(
            f"BUILD_TESTING:BOOL={tests}\nCUGEO_GEOMETRY_CUDA_ARCHITECTURES:STRING=89\n")

    def projection(self, entries: str) -> None:
        (self.prefix / "cugeo-geometry-cudf-build/CMakeCache.txt").write_text(entries)

    def check(self, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / "tools/check_sdk_header_rebuild.sh"), "--prefix", str(self.prefix)],
                              capture_output=True, text=True, env={"PATH": f"{self.shim}:/usr/bin:/bin", "FAKE_DEPS": str(self.deps), "FAKE_GREP_FAILS": ""} | env)

    def calls(self) -> list[str]:
        return (self.repo / "tools/calls").read_text().splitlines()

    def test_a_prefix_built_with_tests_is_built_with_tests_and_its_architecture(self) -> None:
        result = self.check(FAKE_BUILD_FAILS="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("--tests", self.calls()[0].split())
        self.assertIn("--arch 89", self.calls()[0])

    def test_a_prefix_built_without_tests_is_built_without_them(self) -> None:
        self.cache("OFF")
        self.assertEqual(self.check(FAKE_BUILD_FAILS="1").returncode, 1)
        self.assertNotIn("--tests", self.calls()[0].split())

    def test_each_build_keeps_the_prefix_cugeo_proj_selection(self) -> None:
        external = self.work / "other install"
        for name, entries, selection in (
                ("installed by proj", None, ""),
                ("OFF", "CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=OFF\n", "--without-cugeo-proj "),
                ("another install", "CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=ON\n"
                                    f"cugeo_proj_DIR:PATH={external}/lib/cmake/cugeo_proj\n",
                 f"--cugeo-proj-prefix {external} ")):
            with self.subTest(name):
                if entries is not None:
                    self.projection(entries)
                (self.repo / "tools/calls").unlink(missing_ok=True)
                self.assertEqual(self.check(FAKE_REBUILDS="1").returncode, 0)
                for call in self.calls():
                    self.assertEqual(call.count("cugeo-proj"), selection.count("cugeo-proj"), call)
                    self.assertIn(selection, call)

    def test_a_prefix_without_a_recorded_cugeo_proj_selection_fails_the_check(self) -> None:
        self.projection("BUILD_TESTING:BOOL=ON\n")
        result = self.check(FAKE_REBUILDS="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("records no CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ", result.stderr)
        self.assertFalse((self.repo / "tools/calls").exists())

    def test_a_failing_dependency_query_fails_the_check(self) -> None:
        result = self.check(FAKE_DEPS_FAIL="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("ninja -t deps failed", result.stderr)

    def test_no_dependent_of_the_header_fails_the_check(self) -> None:
        self.deps.write_text(CONSUMER)
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("the check compared nothing", result.stderr)

    def test_a_dependency_path_with_a_space_is_found(self) -> None:
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("compared nothing", result.stderr)
        self.assertIn("arrow_table_import.cpp.o was not rebuilt after", result.stderr)

    def test_a_touched_source_whose_object_is_outside_the_build_fails_the_check(self) -> None:
        self.deps.write_text("CMakeFiles/other.o: #deps 1, deps mtime 1 (VALID)\n"
                             f"    {self.prefix}/cugeo-geometry-cuda-sdk/include/cugeo/geometry/cuda/api.hpp\n")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("is not compiled by exactly one object", result.stderr)

    def test_a_check_whose_builds_behave_passes(self) -> None:
        result = self.check(FAKE_REBUILDS="1")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_an_sdk_header_named_as_a_rebuild_reason_fails_the_check(self) -> None:
        result = self.check(FAKE_REBUILDS="1", FAKE_EXPLAIN="ninja explain: x older than ../cugeo-geometry-cuda-sdk/include/a.h")
        self.assertEqual(result.returncode, 1)
        self.assertIn("because of an SDK header that did not change", result.stderr)

    def test_a_grep_error_is_not_taken_for_no_match(self) -> None:
        for pattern, message in (("cugeo-geometry-cuda-sdk/include", "grep failed with status 2"),
                                 ("CUGEO_GEOMETRY_CUDA_HEADER_REBUILD_PROBE", "grep failed with status 2")):
            with self.subTest(pattern=pattern):
                result = self.check(FAKE_REBUILDS="1", FAKE_GREP_FAILS=pattern,
                                    FAKE_EXPLAIN="ninja explain: x older than ../cugeo-geometry-cuda-sdk/include/a.h")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(message, result.stderr)

    def test_the_header_is_restored_when_the_check_fails(self) -> None:
        header = self.repo / "backends/cuda/include/cugeo/geometry/cuda/api.hpp"
        header.write_text("original\n")
        self.assertEqual(self.check().returncode, 1)
        self.assertEqual(header.read_text(), "original\n")


if __name__ == "__main__":
    unittest.main()
