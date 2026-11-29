# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of cugeo-geometry-cudf CMake test registration: helper commands and properties reach ctest unchanged,
an odd TEST_PROPERTIES count stops configure, a registration file with no test source beside it and a test source
that no target builds stop configure, and the CUDA exhaustion target uses selected architectures.

Command and property cases compare native and helper entries in ``ctest --show-only=json-v1``. The architecture
case executes the target's registration file with the helper and reads CMake's generated target property.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "backends/cudf/cmake/CugeoGeometryCudfTest.cmake"
CUDA_EXHAUSTION = ROOT / "backends/cudf/tests/cuda_exhaustion_test.native.cmake"
CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"

# Values a quoting or list round trip could change: a leading newline, a bracket-argument close, a list
# separator, an escaped separator, an empty value, quotes, variable and generator syntax, backslashes and a
# keyword of neither helper.
VALUES = ["\nleading newline", "close ]==] bracket", "]]", "a;b", "a\\;b", "", 'say "hi"', "${HOME} $ENV{HOME} $",
          "$<1:x>", "back\\slash", "trailing\\", "x\\", "NAME", " spaced "]

PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    set(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY ON)
    function(add_executable name)
      _add_executable(${{name}} IMPORTED)
      set_target_properties(${{name}} PROPERTIES IMPORTED_LOCATION /bin/true)
    endfunction()
    include("{module}")
    {body}
    """)


def quoted(value: str) -> str:
    """Returns ``value`` as a CMake quoted argument that evaluates to it."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$") + '"'


class CugeoGeometryCudfTestRegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)

    def configure(self, body: str) -> subprocess.CompletedProcess[str]:
        source = self.work / "source"
        shutil.rmtree(source, ignore_errors=True)
        source.mkdir()
        (source / "CMakeLists.txt").write_text(PROJECT.format(module=MODULE.as_posix(), body=body))
        return subprocess.run([CMAKE, "-S", str(source), "-B", str(self.work / "build")], capture_output=True,
                              text=True, check=False)

    def entries(self, body: str) -> dict[str, dict]:
        configured = self.configure(body)
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
        shown = subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "--show-only=json-v1"],
                               capture_output=True, text=True, check=True)
        entries = {}
        for test in json.loads(shown.stdout)["tests"]:
            properties = {p["name"]: p["value"] for p in test.get("properties", []) if p["name"] != "BACKTRACE"}
            entries[test["name"]] = {"command": test.get("command"), "properties": properties}
        return entries

    def assert_same(self, entries: dict[str, dict], native: str, helper: str, value: str) -> None:
        self.assertIn(native, entries)
        self.assertIn(helper, entries)
        self.assertEqual(entries[helper], entries[native], f"value {value!r}")

    def test_command_arguments_reach_ctest_as_native_add_test_leaves_them(self) -> None:
        body = ["add_executable(probe probe.cpp)"]
        for index, value in enumerate(VALUES):
            arguments = f"{quoted(value)} tail {quoted(value)}"
            body.append(f"add_test(NAME native_command_{index} COMMAND probe {arguments})")
            body.append(f"cugeo_geometry_cudf_add_test_command(helper_command_{index} COMMAND probe {arguments})")
            body.append(f"add_test(NAME native_args_{index} COMMAND helper_args_{index} {arguments})")
            body.append(f"cugeo_geometry_cudf_add_test(helper_args_{index} probe.cpp CXX_FLAGS ARGS {arguments})")
        entries = self.entries("\n".join(body))
        for index, value in enumerate(VALUES):
            self.assert_same(entries, f"native_command_{index}", f"helper_command_{index}", value)
            self.assert_same(entries, f"native_args_{index}", f"helper_args_{index}", value)

    def test_property_values_reach_ctest_as_native_set_tests_properties_leaves_them(self) -> None:
        body = ["add_executable(probe probe.cpp)"]
        for index, value in enumerate(VALUES):
            properties = (f"WORKING_DIRECTORY {quoted(value)} FIXTURES_REQUIRED {quoted(value)} "
                          f"RESOURCE_LOCK {quoted(value)}")
            body.append(f"add_test(NAME native_command_{index} COMMAND probe)")
            body.append(f"set_tests_properties(native_command_{index} PROPERTIES {properties})")
            body.append(f"cugeo_geometry_cudf_add_test_command(helper_command_{index} COMMAND probe "
                        f"TEST_PROPERTIES {properties})")
            body.append(f"add_test(NAME native_args_{index} COMMAND helper_args_{index})")
            body.append(f"set_tests_properties(native_args_{index} PROPERTIES {properties})")
            body.append(f"cugeo_geometry_cudf_add_test(helper_args_{index} probe.cpp CXX_FLAGS TEST_PROPERTIES {properties})")
        entries = self.entries("\n".join(body))
        for index, value in enumerate(VALUES):
            if value:
                self.assertIn("WORKING_DIRECTORY", entries[f"native_command_{index}"]["properties"])
            self.assert_same(entries, f"native_command_{index}", f"helper_command_{index}", value)
            self.assert_same(entries, f"native_args_{index}", f"helper_args_{index}", value)

    def test_an_odd_test_properties_count_stops_the_configure(self) -> None:
        for call in ("cugeo_geometry_cudf_add_test_command(odd COMMAND probe TEST_PROPERTIES DEPENDS a RESOURCE_LOCK)",
                     "cugeo_geometry_cudf_add_test(odd probe.cpp CXX_FLAGS TEST_PROPERTIES DEPENDS)"):
            with self.subTest(call=call):
                configured = self.configure(f"add_executable(probe probe.cpp)\n{call}")
                self.assertNotEqual(configured.returncode, 0)
                self.assertIn("TEST_PROPERTIES takes <property> <value> pairs", configured.stderr)

    def configure_files(self, files: dict[str, str], body: str, languages: str = "NONE") -> subprocess.CompletedProcess:
        """Configures a project holding ``files`` that includes the module and runs ``body``."""
        source = self.work / "files-source"
        shutil.rmtree(source, ignore_errors=True)
        for name, content in files.items():
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            (source / name).write_text(content)
        (source / "CMakeLists.txt").write_text(textwrap.dedent(f"""\
            cmake_minimum_required(VERSION 3.28)
            project(files_fixture {languages})
            enable_testing()
            set(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY ON)
            include("{MODULE.as_posix()}")
            {body}
            """))
        return subprocess.run([CMAKE, "-S", str(source), "-B", str(self.work / "files-build")],
                              capture_output=True, text=True, check=False)

    def test_registration_files_load_by_kind_in_sorted_order_beside_their_sources(self) -> None:
        def registers(name: str) -> str:
            return f'message(STATUS "loaded {name}")\nadd_test(NAME {name} COMMAND true)'

        files = {"tests/b_test.cpp": "", "tests/b_test.native.cmake": registers("b"),
                 "tests/a_test.cu": "", "tests/a_test.native.cmake": registers("a"),
                 "tools/check.py": "", "tools/check.native.cmake": registers("check"),
                 "tests/a_test.sanitizer.cmake": 'message(FATAL_ERROR "native loads a sanitizer file")'}
        configured = self.configure_files(files, "cugeo_geometry_cudf_include_registrations(native)")
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
        loaded = [line.removeprefix("-- loaded ") for line in configured.stdout.splitlines()
                  if line.startswith("-- loaded ")]
        self.assertEqual(loaded, ["a", "b", "check"])

    def test_a_registration_file_with_no_test_source_stops_the_configure(self) -> None:
        files = {"tests/orphan_test.native.cmake": 'add_test(NAME orphan COMMAND true)'}
        configured = self.configure_files(files, "cugeo_geometry_cudf_include_registrations(native)")
        self.assertNotEqual(configured.returncode, 0, configured.stdout)
        self.assertIn("orphan_test.native.cmake: no test source orphan_test.cpp, .cu or .py beside it",
                      " ".join(configured.stderr.split()))
        files["tests/orphan_test.py"] = ""
        configured = self.configure_files(files, "cugeo_geometry_cudf_include_registrations(native)")
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)

    def test_a_registration_file_that_adds_no_target_and_no_test_stops_the_configure(self) -> None:
        for name, content in {"blank": "", "line comment": "# add_test(NAME x COMMAND true)\n",
                              "bracket comment": "#[[ add_test(NAME x COMMAND true) ]]\n",
                              "dead branch": "if(FALSE)\n  add_test(NAME x COMMAND true)\nendif()\n"}.items():
            with self.subTest(name):
                files = {"tests/empty_test.cpp": "", "tests/empty_test.native.cmake": content}
                configured = self.configure_files(files, "cugeo_geometry_cudf_include_registrations(native)")
                self.assertNotEqual(configured.returncode, 0, configured.stdout)
                self.assertIn("empty_test.native.cmake: adds no target and no test",
                              " ".join(configured.stderr.split()))
        files = {"tests/empty_test.cpp": "", "tests/empty_test.native.cmake": "add_test(NAME x COMMAND true)"}
        configured = self.configure_files(files, "cugeo_geometry_cudf_include_registrations(native)")
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)

    def test_a_test_source_that_no_target_or_script_entry_runs_stops_the_configure(self) -> None:
        check = "cugeo_geometry_cudf_check_test_sources_registered()"
        python = 'cugeo_geometry_cudf_add_test_command(script_entry COMMAND "${CMAKE_COMMAND}" -E true "${CMAKE_CURRENT_SOURCE_DIR}/%s")'
        classes = {
            "a _test source": "tests/probe_test.cpp",
            "a source of another name": "tests/cudf_pinned_pool_getter.cpp",
            "a CUDA source": "tests/probe.cu",
            "a C source": "tests/support/probe.c",
            "a nested source": "tests/support/nested/probe_test.cpp",
            "a Python test": "tests/check_something.py",
            "a nested Python test": "tests/support/nested/check.py",
            "a tools script": "tools/validate_patch.py",
        }
        for name, source in classes.items():
            with self.subTest(name):
                files = {source: ""}
                configured = self.configure_files(files, check, "CXX")
                self.assertNotEqual(configured.returncode, 0, configured.stdout)
                self.assertIn(f"test sources that no target compiles and no test runs: {source}",
                              " ".join(configured.stderr.split()))
                if source.endswith(".py"):
                    body = f"{python % source}\n{check}"
                elif source.endswith((".cpp", ".c")):
                    body = f"add_executable(probe {source})\n{check}"
                else:
                    body = f"{check[:-1]}EXEMPT {source})"
                configured = self.configure_files(files, body, "C CXX")
                self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)

    def test_an_exemption_that_is_absent_or_registered_stops_the_configure(self) -> None:
        files = {"tests/helper.py": "", "tests/built_test.cpp": "int main() { return 0; }\n",
                 "tests/support/helper.hpp": "", "tests/fixtures/generate.py": ""}
        build = "add_executable(built tests/built_test.cpp)\n"
        refused = {
            "a missing source": ("EXEMPT tests/gone.py", "does not exist or is registered"),
            "a compiled source": ("EXEMPT tests/helper.py tests/built_test.cpp", "does not exist or is registered"),
            "a missing directory": ("EXEMPT_DIRECTORIES tests/gone", "does not exist"),
            "a directory holding a compiled source": ("EXEMPT tests/helper.py EXEMPT_DIRECTORIES tests",
                                                      "holds the registered"),
        }
        for name, (arguments, message) in refused.items():
            with self.subTest(name):
                configured = self.configure_files(
                    files, f"{build}cugeo_geometry_cudf_check_test_sources_registered({arguments})", "CXX")
                self.assertNotEqual(configured.returncode, 0, configured.stdout)
                self.assertIn(message, " ".join(configured.stderr.split()))
        configured = self.configure_files(
            files, f"{build}cugeo_geometry_cudf_check_test_sources_registered("
                   "EXEMPT tests/helper.py EXEMPT_DIRECTORIES tests/fixtures)", "CXX")
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)

    def test_cuda_exhaustion_uses_selected_architectures(self) -> None:
        source = self.work / "cuda-source"
        source.mkdir()
        (source / "tests").mkdir()
        (source / "src").mkdir()
        (source / "tests/cuda_exhaustion_test.cpp").write_text("int main() { return 0; }\n")
        (source / "src/point_region_knn_extremum.cu").touch()
        (source / "CMakeLists.txt").write_text(textwrap.dedent(f"""\
            cmake_minimum_required(VERSION 3.28)
            project(cuda_architecture_fixture LANGUAGES CXX)
            set(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY ON)
            set(CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES 103)
            foreach(dependency cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cudart)
              add_library(${{dependency}} INTERFACE IMPORTED)
            endforeach()
            function(_cugeo_geometry_cudf_native_test_link_closure target)
            endfunction()
            include("{MODULE.as_posix()}")
            include("{CUDA_EXHAUSTION.as_posix()}")
            file(GENERATE OUTPUT "${{CMAKE_CURRENT_BINARY_DIR}}/architectures.txt"
              CONTENT "$<TARGET_PROPERTY:cugeo_geometry_cudf_cuda_exhaustion_test,CUDA_ARCHITECTURES>")
            """))
        build = self.work / "cuda-build"
        configured = subprocess.run([CMAKE, "-S", str(source), "-B", str(build)],
                                    capture_output=True, text=True, check=False)
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
        self.assertEqual((build / "architectures.txt").read_text(), "103")


if __name__ == "__main__":
    unittest.main()
