# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the cugeo-geometry-cudf sanitizer registration, backends/cudf/cmake/CugeoGeometryCudfSanitizerTests.cmake and
the tests/*.sanitizer.cmake files it loads: which sanitizer command and skip each registered entry carries.
Memcheck, racecheck and synccheck entries run the generic command, with no minimum version, and skip only when no
sanitizer is found. An initcheck entry uses the 2026.3 floor, so it skips
under an older sanitizer as well. At or above that floor, WKB TYPE and source-rejection encoding initcheck carry separately attributed
copy-bitmask-padding classifications and skip code 77 while running the sanitizer. Under a sanitizer older than ComputeSanitizer.cmake's floor every entry labelled
``sanitizer``, the Python probes included, fails with its refusal. Each ``cugeo_geometry_cudf_libcudf_defect_*`` entry
expects its defect fixed when the resolved libcudf version is at or above the defect's recorded upstream fix
version, or when ``CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS`` names it, and present otherwise.

Each case configures a fixture project that includes the module itself and holds a copy of each sanitizer
registration file beside a stand-in source, with the sanitizer command and skip variables the cugeo-geometry-cudf
CMakeLists.txt sets read from that file, and with stand-in test executables, and reads
the registered entries from ``ctest --show-only=json-v1``. Every entry the fixture lists is one of three kinds, or
the case fails and names the entry: a sanitizer registration, whose command starts with the runner prefix
``/bin/sh <runner> <sanitizer>``, carries a named waiver parsed by ``membership.ctest.sanitizer_waiver``,
or is the stub's exact shell text followed by ``skip`` and the arguments it ignores, and which carries exactly one ``--tool`` that POLICY covers; a Python check, named by its script; or a
non-sanitizer test the module registers, named in NON_SANITIZER_TESTS. A registration may be wrapped: the Python
stand-in, the pinned pool memcheck script, then the command line that script's own parser accepts, which ends in
``--`` and the runner or the stub, checked as any registration is. The script decides what it accepts: the guard
calls its command-line function on the entry's words, and an entry that function rejects fails and names the
entry. The script itself is not a Python check, so a wrapper around anything else fails. A name listed twice fails
too, so every listed entry is checked. The Python interpreter and the test executables have distinct stand-ins, so
one cannot pass for the other. No GPU or libcudf is needed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from membership.ctest import sanitizer_waiver

CUDF = ROOT / "backends/cudf"
MODULE = CUDF / "cmake/CugeoGeometryCudfSanitizerTests.cmake"
REGISTRATIONS = sorted((CUDF / "tests").glob("*.sanitizer.cmake"))
HELPERS = CUDF / "cmake/CugeoGeometryCudfTest.cmake"
SANITIZER_MODULE = ROOT / "backends/cuda/cmake/ComputeSanitizer.cmake"
RUNNER = ROOT / "backends/cuda/cmake/run_compute_sanitizer.sh"
CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"

NO_SEARCH = (f"-DCMAKE_MAKE_PROGRAM={shutil.which('make') or 'make'}",
             "-DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF", "-DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF",
             "-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=OFF", "-DCMAKE_FIND_USE_CMAKE_PATH=OFF")

# The variables the module reads, as cugeo-geometry-cudf CMakeLists.txt sets them:
# from the initcheck command through the generic command's skip code.
SETUP = re.compile(r"^ *cugeo_geometry_cuda_sanitizer_command\(CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND\b.*?"
                   r"set\(CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP SKIP_RETURN_CODE 77\)\n *endif\(\)\n", re.DOTALL | re.MULTILINE)

PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    set(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY ON)
    set(Python3_EXECUTABLE {python})
    set(CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON {python})
    function(add_executable name)
      _add_executable(${{name}} IMPORTED)
      set_target_properties(${{name}} PROPERTIES IMPORTED_LOCATION {native})
    endfunction()
    foreach(_command target_include_directories target_link_libraries target_compile_options
                     target_compile_definitions)
      cmake_language(EVAL CODE "function(${{_command}})\nendfunction()")
    endforeach()
    include("{helpers}")
    include("{sanitizer_module}")
    {setup}
    include("{module}")
    foreach(_binary {binaries})
      if(NOT TARGET ${{_binary}})
        add_executable(${{_binary}})
      endif()
    endforeach()
    """)

# The registered tools run under any found sanitizer at or above ComputeSanitizer.cmake's floor except initcheck,
# which requires 2026.3 or newer. An unknown tool fails until its command and skip policy are declared here.
POLICY = {"memcheck": {"2026.3.0": "runs", "2026.2.1": "runs", None: "skips"},
          "initcheck": {"2026.3.0": "runs", "2026.2.1": "skips", None: "skips"},
          "racecheck": {"2026.3.0": "runs", "2026.2.1": "runs", None: "skips"},
          "synccheck": {"2026.3.0": "runs", "2026.2.1": "runs", None: "skips"}}
PYTHON = "/bin/true"
NATIVE = "/bin/false"
# The scripts of the Python checks the module registers, under the fixture's tests directory, and the names of its
# non-sanitizer native tests. An entry that is neither is a failure until it is added here.
PYTHON_CHECKS = {"libcudf_defect_check.py", "test_libcudf_defect_check.py", "test_cudf_pinned_pool_memcheck.py"}
# The script that wraps a sanitizer command, and the function of it that parses its command line.
WRAPPER = "cudf_pinned_pool_memcheck.py"
WRAPPER_PARSER = "parse_command_line"
NON_SANITIZER_TESTS = {"cugeo_geometry_cudf_libcudf_scalar_replace_null_payload",
                       "cugeo_geometry_cudf_libcudf_scalar_replace_null_scalar"}
# The defects the module checks, and those with a recorded upstream fix version, which a libcudf at or above it
# is expected to have fixed.
DEFECTS = {"arrow-slice-bounds", "copy-bitmask", "to-arrow-host-null-payload", "concatenate-null-payload",
           "scalar-replace-null-payload", "contiguous-split", "parquet-page-count-scan", "parquet-page-descriptor",
           "minmax-allocation-failure"}
FIXED_BY_VERSION = {"minmax-allocation-failure"}
# A reason the shell reads literally inside double quotes: none of ", \, $ and a backtick.
STUB = re.compile(r'echo "SKIP (?P<reason>[^"\\$`]*)" && exit 77')



# The entry that keeps libcudf's default pinned pool to show the linked libcudf still leaks it.
POOL_LEAK_CHECK = "cugeo_geometry_cudf_libcudf_pinned_pool_leak_memcheck"
# The image option that builds ST_Transform; the fixture sets it unless a case states otherwise. Without it the
# transform test exits 77 before any transform, so its sanitizer entries run the sanitizer and skip with it.
WITH_CUGEO_PROJ = "-DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=ON"
TRANSFORM_ENTRIES = {f"cugeo_geometry_cudf_live_stage_transform_test_{tool}"
                     for tool in ("memcheck", "racecheck", "initcheck")}
WKB_INITCHECK = "cugeo_geometry_cudf_live_wkb_type_test_initcheck"
WKB_EXTERNAL_DEFECT = "libcudf-copy-bitmask-padding"
SOURCE_INITCHECK = "cugeo_geometry_cudf_source_rejection_encoding_initcheck"
SOURCE_EXTERNAL_DEFECT = "libcudf-copy-bitmask-padding-source-rejections"
BAG_INITCHECK = "cugeo_geometry_cudf_bag_comparison_test_initcheck"
BAG_EXTERNAL_DEFECT = "cub-scan-tail-initcheck"
TOPK_MEMCHECK = "cugeo_geometry_cudf_live_stage_knn_top_k_test_target_partitions_memcheck"
TOPK_SCALAR_KEY_MEMCHECK = "cugeo_geometry_cudf_live_stage_knn_top_k_test_scalar_key_memcheck"
TOPK_EXTERNAL_DEFECT = "cub-device-topk-memcheck"
EXTERNAL_DEFECTS = {WKB_INITCHECK: WKB_EXTERNAL_DEFECT, SOURCE_INITCHECK: SOURCE_EXTERNAL_DEFECT,
                    BAG_INITCHECK: BAG_EXTERNAL_DEFECT, TOPK_MEMCHECK: TOPK_EXTERNAL_DEFECT,
                    TOPK_SCALAR_KEY_MEMCHECK: TOPK_EXTERNAL_DEFECT}
NAMED_MEMCHECK = {*(f"cugeo_geometry_cudf_live_arrow_table_import_test_{part}_{n}_memcheck"
                    for part in ("columns", "selections") for n in range(3)),
                  "cugeo_geometry_cudf_arrow_import_waits_test_memcheck",
                  "cugeo_geometry_cudf_live_arrow_incremental_import_test_memcheck"}


# One captured result-copy diagnostic; repetition represents the two padded masks.
SOURCE_COPY_REPORT = """\
========= Host API memory access error at host access to 0x12c0022e00 of size 64 bytes
=========     Uninitialized access to 0x12c0022e00 on access by cudaMemcpy source
=========     Saved host backtrace up to driver entry point at error
=========         Host Frame: cudaMemcpyBatchAsync [0xc7aab] in librmm.so
=========         Host Frame: rmm::_RMM_26_10::detail::memcpy_async(void*, void const*, unsigned long, cuda::__4::stream_ref) [0x218c3] in librmm.so
=========         Host Frame: rmm::_RMM_26_10::device_buffer::copy_async(void const*, unsigned long) [0x24517] in librmm.so
=========         Host Frame: rmm::_RMM_26_10::device_buffer::device_buffer(void const*, unsigned long, unsigned long, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>) [0x25753] in librmm.so
=========         Host Frame: rmm::_RMM_26_10::device_buffer::device_buffer(void const*, unsigned long, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>) [0x25f6f] in librmm.so
=========         Host Frame: cudf::detail::copy_bitmask(unsigned int const*, int, int, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x7c7dd3] in libcudf.so
=========         Host Frame: cudf::detail::copy_bitmask(cudf::column_view const&, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x7c8233] in libcudf.so
=========         Host Frame: cudf::column::column(cudf::column_view, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x7de373] in libcudf.so
=========         Host Frame: cugeo::geometry::cudf::detail::stage::result_columns(cugeo::geometry::cudf::detail::stage::Env&, cugeo::geometry::cudf::detail::stage::Frame const&, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>, cugeo::geometry::cudf::detail::stage::MixedGeometryEncoding) [0x5b542b] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: cugeo::geometry::cudf::detail::stage::StageRuntime::finish(cugeo::geometry::cudf::detail::ProgramTableBinding const&, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x5c1347] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: cugeo::geometry::cudf::detail::run_stage_program(cugeo::geometry::cudf::detail::AdmittedStageProgram&, cugeo::geometry::cudf::detail::NativeResultOps const&, cugeo::geometry::cudf::detail::stage::ResultSink*) [0x576267] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: cugeo::geometry::cudf::detail::execute_stage_program(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*, cugeo_geometry_cudf_execute_desc const*, cugeo_geometry_cudf_table_chunk_stream const*, std::span<cugeo_geometry_cudf_table_partition_stream const, 18446744073709551615ul>, cugeo::geometry::cudf::detail::NativeResultOps const&) [0x578d47] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: cugeo::geometry::cudf::detail::runtime_execute_streamed(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*, cugeo_geometry_cudf_execute_desc const*, cugeo_geometry_cudf_table_chunk_stream const*, cugeo_geometry_cudf_table_partition_stream const*, unsigned long, cugeo_geometry_cudf_result**, cugeo_geometry_cudf_diagnostic*) [0x799523] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: (anonymous namespace)::Executor::run(cugeo::geometry::cudf::test::stage_builder::StageProgramBuilder&, std::vector<(anonymous namespace)::Input, std::allocator<(anonymous namespace)::Input> >, (anonymous namespace)::Chunks*, (anonymous namespace)::Chunks*) [clone .constprop.0] [0x7f0fff] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: (anonymous namespace)::source_rejection_encoding((anonymous namespace)::Executor&, (anonymous namespace)::Context const&) [0x7fdcb3] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========         Host Frame: main [0x2f86db] in cugeo_geometry_cudf_live_stage_limit_row_errors_test
=========\x20
"""
SOURCE_COPY_COMPLETE = ("[section source_rejection_encoding] 0.6 s, 41 executions\n"
                        "row-level errors under LIMIT: 42 checks PASS\n")


class CugeoGeometryCudfSanitizerRegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        text = "".join(path.read_text() for path in [MODULE, *REGISTRATIONS])
        cls.binaries = sorted(set(re.findall(r"\$<TARGET_FILE:(\w+)>", text)) | {
            "cugeo_geometry_cudf_filegdb_scalar_test", "cugeo_geometry_cudf_filegdb_text_test",
            "cugeo_geometry_cudf_filegdb_datetime_test", "cugeo_geometry_cudf_live_filegdb_source_test",
        })
        setup = SETUP.search((CUDF / "CMakeLists.txt").read_text())
        assert setup, "CMakeLists.txt no longer sets the sanitizer command and skip variables as this test reads them"
        cls.setup = setup.group(0)
        spec = importlib.util.spec_from_file_location("pinned_pool_memcheck", CUDF / "tests" / WRAPPER)
        cls.wrapper_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.wrapper_module)
        assert hasattr(cls.wrapper_module, WRAPPER_PARSER), f"{WRAPPER} has no {WRAPPER_PARSER}"

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        source = self.work / "source"
        (source / "tests").mkdir(parents=True)
        for registration in REGISTRATIONS:
            shutil.copy(registration, source / "tests" / registration.name)
            (source / "tests" / registration.name.replace(".sanitizer.cmake", ".cpp")).touch()
        self.python_checks = {str(source / "tests" / script) for script in PYTHON_CHECKS}
        self.wrapper = str(source / "tests" / WRAPPER)
        self.geopackage_prefix = [PYTHON, str(source / "tests/geopackage_source_oracle.py"), NATIVE, "sanitize"]
        (source / "CMakeLists.txt").write_text(PROJECT.format(
            python=PYTHON, native=NATIVE, helpers=HELPERS.as_posix(), sanitizer_module=SANITIZER_MODULE.as_posix(),
            setup=self.setup, module=MODULE.as_posix(), binaries=" ".join(self.binaries)))

    def sanitizer_kind(self, command: list[str]) -> str | None:
        """``runner``, ``waiver`` or ``stub`` when ``command`` is one, else None. A waiver is parsed by
        ``membership.ctest.sanitizer_waiver``; its remaining command must start with the selected sanitizer.
        The runner's first three words are
        ``/bin/sh <runner> <sanitizer>`` (the ``--tool`` that follows is checked in ``entries``). The stub's shell
        text is exactly ``echo "SKIP <reason>" && exit 77`` under ``/bin/sh -c``, followed by ``skip`` and the
        arguments it ignores."""
        try:
            waiver = sanitizer_waiver(command)
        except ValueError as error:
            self.fail(f"malformed sanitizer waiver: {error}: {command}")
        if waiver is not None:
            _, inner = waiver
            if command[:2] == ["/bin/sh", str(RUNNER)] and inner[:1] == [str(self.sanitizer)]:
                return "waiver"
            return None
        if command[:3] == ["/bin/sh", str(RUNNER), str(self.sanitizer)]:
            return "runner"
        if command[:2] == ["/bin/sh", "-c"] and len(command) > 3 and STUB.fullmatch(command[2]) \
                and command[3] == "skip":
            return "stub"
        return None

    def classify(self, name: str, command: list[str], labels: list[str]) -> tuple[str, list[str]]:
        """Returns the kind of entry ``name``, one of ``runner``, ``waiver``, ``stub``, ``python`` and ``native``, with its
        sanitizer command (``command`` itself unless the entry is wrapped), and fails on an entry that is none of
        them. The pinned-pool wrapper's command-line function returns every word after its ``--``. The GeoPackage
        oracle forwards every word after its executable and ``sanitize`` mode. An entry that resembles a
        sanitizer registration and differs is a failure, not an entry to skip."""
        kind = self.sanitizer_kind(command)
        if kind:
            return kind, command
        if command[:2] == [PYTHON, self.wrapper]:
            usage = io.StringIO()
            try:
                with contextlib.redirect_stderr(usage):
                    expect_leak, configured_identity, inner = getattr(self.wrapper_module, WRAPPER_PARSER)(command[2:])
            except (SystemExit, Exception) as rejected:
                self.fail(f"{name}: {WRAPPER} rejects its command line ({type(rejected).__name__} {rejected}): "
                          f"{usage.getvalue().strip()}: {command}")
            if name in {"cugeo_geometry_cudf_libcudf_pinned_pool_leak_memcheck",
                        "cugeo_geometry_cudf_libcudf_configured_pinned_pool_memcheck",
                        "cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck"}:
                self.assertTrue(expect_leak, f"{name}: missing removal trigger")
            if name in {"cugeo_geometry_cudf_libcudf_configured_pinned_pool_memcheck",
                        "cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck"}:
                self.assertEqual(configured_identity, self.work / "build/cugeo-geometry-cudf-build-identity.json",
                                 f"{name}: missing configured image binding")
            if command[len(command) - len(inner) - 1:] != ["--", *inner]:
                self.fail(f"{name}: {WRAPPER} runs {inner}, which is not every word after the -- of "
                          f"{command}")
            kind = self.sanitizer_kind(inner)
            if kind:
                return kind, inner
        elif command[:4] == self.geopackage_prefix:
            inner = command[4:]
            kind = self.sanitizer_kind(inner)
            if kind:
                return kind, inner
        elif command[0] == PYTHON and command[1:2] and command[1] in self.python_checks:
            return "python", command
        elif command[0] == NATIVE and name in NON_SANITIZER_TESTS and "sanitizer" not in labels:
            return "native", command
        self.fail(f"{name}: not a sanitizer registration in the form of ComputeSanitizer.cmake, one wrapped by "
                  f"{WRAPPER} around one, a Python check of "
                  f"{sorted(PYTHON_CHECKS)} or a non-sanitizer test {sorted(NON_SANITIZER_TESTS)}: {command}")

    @staticmethod
    def tools(command: list[str]) -> list[str | None]:
        """The value of every ``--tool`` in ``command``, None for one with no value."""
        found = []
        for index, word in enumerate(command):
            if word == "--tool":
                found.append(command[index + 1] if index + 1 < len(command) else None)
            elif word.startswith("--tool="):
                found.append(word.removeprefix("--tool="))
        return found

    def configure(self, version: str | None, extra: tuple[str, ...] = ()) -> list[dict]:
        """Configures the fixture with a stand-in compute-sanitizer printing ``version``, or with none when
        ``version`` is None, and with the cache arguments ``extra``, and returns the tests ctest lists."""
        tree = self.work / "build"
        shutil.rmtree(tree, ignore_errors=True)
        arguments = list(extra)
        self.sanitizer = None
        if version is not None:
            self.sanitizer = self.work / "compute-sanitizer"
            self.sanitizer.write_text(f'#!/bin/sh\necho "Version {version}"\n')
            self.sanitizer.chmod(0o755)
            arguments.append(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={self.sanitizer}")
        configured = subprocess.run([CMAKE, "-S", str(self.work / "source"), "-B", str(tree), *NO_SEARCH,
                                     *arguments], capture_output=True, text=True)
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
        listing = subprocess.run([CTEST, "--test-dir", str(tree), "--show-only=json-v1"], capture_output=True,
                                 text=True, check=True)
        return json.loads(listing.stdout)["tests"]

    def entries(self, version: str | None, extra: tuple[str, ...] = (WITH_CUGEO_PROJ,)) -> dict[str, dict]:
        """Configures the fixture with ``configure`` and the cache arguments ``extra`` and returns the sanitizer
        registrations by name, each with its tool. Fails on a name listed twice, on an entry that is not of a kind
        ``classify`` names, and on a registration whose tool is missing, repeated, valueless or not in POLICY."""
        entries, listed, waivers = {}, {}, {}
        for test in self.configure(version, extra):
            name, command = test["name"], test.get("command") or []
            self.assertTrue(command, f"{name}: has no command")
            if name in listed:
                self.fail(f"{name}: listed twice, as {listed[name]} and as {command}")
            listed[name] = command
            properties = {item["name"]: item["value"] for item in test.get("properties", [])}
            kind, inner = self.classify(name, command, properties.get("LABELS", []))
            if kind not in ("runner", "waiver", "stub"):
                continue
            if kind == "waiver":
                values, invocation = sanitizer_waiver(inner)
                self.assertEqual(invocation[:1], [str(self.sanitizer)], name)
                self.assertEqual(values["--exit-status"], ["9"], name)
                self.assertIn(name, EXTERNAL_DEFECTS, "entry has no attributed external defect")
                self.assertEqual(values["--external-defect"], [EXTERNAL_DEFECTS[name]], name)
                self.assertEqual(properties.get("SKIP_RETURN_CODE"), 77, name)
                waivers[name] = values["--external-defect"][0]
            if name in {"cugeo_geometry_cudf_libcudf_pinned_pool_leak_memcheck",
                        "cugeo_geometry_cudf_libcudf_configured_pinned_pool_memcheck",
                        "cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck",
                        "cugeo_geometry_cudf_pinned_pool_construction_retry_memcheck"}:
                self.assertEqual(self.wrapper_module.error_exitcode(inner), 9,
                                 f"{name}: requires finding exit9")
            if name in {"cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck",
                        "cugeo_geometry_cudf_pinned_pool_construction_retry_memcheck"}:
                self.assertIn("LD_PRELOAD=" + NATIVE, properties.get("ENVIRONMENT", []),
                              f"{name}: missing construction fault preload")
                mode = "construction-failure" if "failure" in name else "construction-retry"
                self.assertEqual(inner[-1], mode, f"{name}: wrong construction mode")
            tools = self.tools(command)
            self.assertEqual(len(tools), 1, f"{name}: needs exactly one --tool, has {tools}: {command}")
            self.assertIn(tools[0], POLICY, f"{name}: --tool {tools[0]} has no policy in this test: {command}")
            entries[name] = {"tool": tools[0], "kind": kind, "command": command, "inner": inner,
                             "skip": properties.get("SKIP_RETURN_CODE"),
                             "environment": properties.get("ENVIRONMENT", [])}
        self.assertTrue(entries, "the module registers no sanitizer entry")
        expected_waivers = {name: defect for name, defect in EXTERNAL_DEFECTS.items()
                            if POLICY[entries[name]["tool"]][version] == "runs"}
        self.assertEqual(waivers, expected_waivers, f"unexpected external declarations at version {version}")
        return entries

    def by_tool(self, entries: dict[str, dict], tool: str) -> dict[str, dict]:
        chosen = {name: entry for name, entry in entries.items() if entry["tool"] == tool}
        self.assertTrue(chosen, f"the module registers no {tool} entry")
        return chosen

    def assert_runs_the_sanitizer(self, name: str, entry: dict) -> None:
        if entry["kind"] not in ("runner", "waiver"):
            self.fail(f"{name}: skips, but its {entry['tool']} should run the sanitizer: {entry['command']}")
        expected_skip = 77 if entry["kind"] == "waiver" or entry["command"][:4] == self.geopackage_prefix else None
        self.assertEqual(entry["skip"], expected_skip, f"{name}: wrong skip code for {entry['kind']}")

    def assert_skips(self, name: str, entry: dict, reason: str) -> None:
        if entry["kind"] != "stub":
            self.fail(f"{name}: runs the sanitizer, but its {entry['tool']} should skip: {entry['command']}")
        self.assertRegex(STUB.fullmatch(entry["inner"][2]).group("reason"), reason, name)
        self.assertEqual(entry["skip"], 77, f"{name}: skips without skip code 77")

    def test_the_arrow_import_memchecks_are_memcheck_entries(self) -> None:
        memchecks = self.by_tool(self.entries("2026.3.0"), "memcheck")
        self.assertLessEqual(NAMED_MEMCHECK, set(memchecks))

    def test_the_csv_memcheck_runs_the_small_fixture_with_full_leak_checking_and_zero_pools(self) -> None:
        memchecks = self.by_tool(self.entries("2026.3.0"), "memcheck")
        self.assertIn("cugeo_geometry_cudf_live_csv_source_test_memcheck", memchecks)
        csv = memchecks["cugeo_geometry_cudf_live_csv_source_test_memcheck"]
        self.assertEqual(csv["command"], ["/bin/sh", str(RUNNER), str(self.sanitizer),
                                         "--tool", "memcheck", "--leak-check", "full",
                                         "--error-exitcode", "9", NATIVE, "--small"],
                         "CSV needs the direct full-leak small-fixture command")
        self.assertLessEqual({"LIBCUDF_PINNED_POOL_SIZE=0", "LIBCUDF_PINNED_POOL_MAX_SIZE=0"},
                             set(csv["environment"]), "CSV needs both zero pinned pools")

    def test_every_leak_checked_memcheck_runs_with_zero_pinned_pools_but_the_pool_leak_check(self) -> None:
        """libcudf has no call that releases its default pinned pool, so every --leak-check full entry runs with
        both pool sizes 0 from the shared helper, except the getter and configured reservation checks, which
        carry neither and grade only their documented known leak."""
        zero = {"LIBCUDF_PINNED_POOL_SIZE=0", "LIBCUDF_PINNED_POOL_MAX_SIZE=0"}
        leak_checked = {name: entry for name, entry in self.by_tool(self.entries("2026.3.0"), "memcheck").items()
                        if "--leak-check" in entry["inner"]}
        reservation_checks = {POOL_LEAK_CHECK, "cugeo_geometry_cudf_libcudf_configured_pinned_pool_memcheck",
                              "cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck"}
        self.assertLessEqual(reservation_checks, set(leak_checked))
        self.assertGreater(len(leak_checked), len(reservation_checks))
        for name, entry in leak_checked.items():
            pools = {item for item in entry["environment"] if item.startswith("LIBCUDF_PINNED_POOL_")}
            with self.subTest(name=name):
                self.assertEqual(pools, set() if name in reservation_checks else zero, entry["environment"])

    def test_the_helper_refuses_pool_sizes_set_on_a_leak_checked_entry(self) -> None:
        cases = {
            "an entry's own pool size": ("COMMAND /bin/true --leak-check full x "
                                         "ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0", "remove LIBCUDF_PINNED_POOL_SIZE=0"),
            "an entry's own maximum": ("COMMAND /bin/true --leak-check=full x "
                                       "ENVIRONMENT LIBCUDF_PINNED_POOL_MAX_SIZE=4096",
                                       "remove LIBCUDF_PINNED_POOL_MAX_SIZE=4096"),
            "the default pool without the leak check script": ("COMMAND /bin/true --leak-check full x "
                                                               "DEFAULT_PINNED_POOL", "DEFAULT_PINNED_POOL is only"),
            "the default pool without leak checking": (
                "COMMAND /bin/true /s/tests/cudf_pinned_pool_memcheck.py --expect-pool-leak -- x DEFAULT_PINNED_POOL",
                "DEFAULT_PINNED_POOL is only"),
        }
        sentinel = ("COMMAND /bin/true /s/tests/cudf_pinned_pool_memcheck.py --expect-pool-leak -- x --leak-check full "
                    "DEFAULT_PINNED_POOL ENVIRONMENT ")
        for sizes in (["LIBCUDF_PINNED_POOL_SIZE=0"], ["LIBCUDF_PINNED_POOL_MAX_SIZE=0"],
                      ["LIBCUDF_PINNED_POOL_SIZE=0", "LIBCUDF_PINNED_POOL_MAX_SIZE=0"]):
            cases[f"the pool leak check's own {' and '.join(sizes)}"] = (sentinel + " ".join(sizes),
                                                                         f"remove {sizes[0]}")
        for case, (arguments, message) in cases.items():
            with self.subTest(case=case):
                self.assertIn(message, self.configure_entry(arguments, succeeds=False))
        self.configure_entry("COMMAND /bin/true --leak-check full x ENVIRONMENT OTHER=1", succeeds=True)
        self.configure_entry("COMMAND /bin/true /s/tests/cudf_pinned_pool_memcheck.py --expect-pool-leak -- x "
                             "--leak-check full DEFAULT_PINNED_POOL ENVIRONMENT OTHER=1", succeeds=True,
                             environment=["OTHER=1"])

    def configure_entry(self, arguments: str, succeeds: bool, environment: list[str] | None = None) -> str:
        """Configures a project that registers one entry through cugeo_geometry_cudf_add_test_command with
        ``arguments`` and returns the configure output, asserting it ``succeeds`` or fails. An entry that
        configures has ``environment``, by default OTHER=1 followed by both zero pool sizes."""
        source = self.work / "entry"
        source.mkdir(exist_ok=True)
        (source / "CMakeLists.txt").write_text(
            f"cmake_minimum_required(VERSION 3.28)\nproject(entry NONE)\nenable_testing()\n"
            f"set(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY ON)\ninclude(\"{HELPERS.as_posix()}\")\n"
            f"cugeo_geometry_cudf_add_test_command(entry {arguments})\n")
        tree = self.work / "entry-build"
        shutil.rmtree(tree, ignore_errors=True)
        configured = subprocess.run([CMAKE, "-S", str(source), "-B", str(tree), *NO_SEARCH], capture_output=True,
                                    text=True)
        output = configured.stdout + configured.stderr
        self.assertEqual(configured.returncode == 0, succeeds, output)
        if succeeds:
            listing = subprocess.run([CTEST, "--test-dir", str(tree), "--show-only=json-v1"], capture_output=True,
                                     text=True, check=True)
            (test,) = json.loads(listing.stdout)["tests"]
            registered = {item["name"]: item["value"] for item in test["properties"]}["ENVIRONMENT"]
            self.assertEqual(registered, environment if environment is not None else
                             ["OTHER=1", "LIBCUDF_PINNED_POOL_SIZE=0", "LIBCUDF_PINNED_POOL_MAX_SIZE=0"])
        return " ".join(output.split())

    def assert_policy(self, version: str | None) -> None:
        entries = self.entries(version)
        for tool, outcomes in POLICY.items():
            for name, entry in self.by_tool(entries, tool).items():
                if outcomes[version] == "runs":
                    self.assert_runs_the_sanitizer(name, entry)
                elif version is None:
                    self.assert_skips(name, entry, "compute-sanitizer not found")
                else:
                    self.assert_skips(name, entry, f"version {version}.*needs 2026.3 or newer")

    def test_a_sanitizer_of_2026_3_runs_every_entry(self) -> None:
        self.assert_policy("2026.3.0")

    def test_an_older_sanitizer_skips_only_the_initcheck_entries(self) -> None:
        self.assert_policy("2026.2.1")

    def test_no_sanitizer_skips_every_entry(self) -> None:
        self.assert_policy(None)

    def test_an_image_without_cugeo_proj_skips_the_transform_entries_with_their_test(self) -> None:
        """The transform test exits 77 in an image without cugeo-proj, so each of its entries carries skip code 77
        while still running the sanitizer it would run with cugeo-proj; every other entry is unchanged."""
        for version in ("2026.3.0", "2026.2.1", None):
            with self.subTest(version=version):
                with_proj = self.entries(version)
                without = self.entries(version, ())
                self.assertEqual(set(without), set(with_proj))
                self.assertLessEqual(TRANSFORM_ENTRIES, set(without))
                for name, entry in without.items():
                    if name in TRANSFORM_ENTRIES:
                        self.assertEqual(entry["command"], with_proj[name]["command"], name)
                        self.assertEqual(entry["skip"], 77, f"{name}: does not skip with its test")
                    else:
                        self.assertEqual(entry, with_proj[name], name)

    def test_under_the_sanitizer_floor_every_sanitizer_entry_fails_with_the_refusal(self) -> None:
        """ComputeSanitizer.cmake refuses sanitizers older than 2026.2.1. Every entry labelled ``sanitizer``, the
        Python probes that read the sanitizer themselves included, starts with the refusal, directly or after the
        known oracle or pinned-pool wrapper prefix, and fails without running anything."""
        refusal = (f'echo "SANITIZER VERSION REFUSED: {self.work}/compute-sanitizer is version 2026.1.1, and '
                   'sanitizer ctests need 2026.2.1 or newer, set CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER to one" && exit 1')
        refused, direct = [], []
        for test in self.configure("2026.1.1"):
            properties = {item["name"]: item["value"] for item in test.get("properties", [])}
            if "sanitizer" not in properties.get("LABELS", []):
                continue
            name, command = test["name"], test["command"]
            wrapped = command[:2] == [PYTHON, self.wrapper]
            inner = command[command.index("--") + 1:] if wrapped else command
            if command[:4] == self.geopackage_prefix:
                wrapped, inner = True, command[4:]
            with self.subTest(name=name):
                self.assertEqual(inner[:4], ["/bin/sh", "-c", refusal, "refuse"], command)
            refused.append(name)
            if not wrapped:
                # The fixture's Python is /bin/true, so only an unwrapped entry runs its own command here.
                direct.append(name)
        probes = {f"cugeo_geometry_cudf_libcudf_defect_{defect}" for defect in DEFECTS - {"arrow-slice-bounds",
                                                                                   "minmax-allocation-failure"}}
        self.assertLessEqual(probes, set(refused))
        ran = subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "-V", "-R",
                              "^(" + "|".join(map(re.escape, direct)) + ")$"], capture_output=True, text=True)
        results = dict(re.findall(r"Test +#\d+: (\S+) \.*\s*\**(Passed|Skipped|Failed)", ran.stdout))
        self.assertEqual(results, dict.fromkeys(direct, "Failed"), ran.stdout)
        self.assertEqual(len(re.findall(r"(?m)^\d+: SANITIZER VERSION REFUSED: ", ran.stdout)), len(direct),
                         ran.stdout)

    def expectations(self, libcudf_version: str, fixed: str = "") -> dict[str, str]:
        """The ``--expect`` of each defect entry of a fixture configured with the resolved libcudf version
        ``libcudf_version`` and ``CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS`` set to ``fixed``, by defect. Fails on a
        defect entry that carries no single ``--defect`` and ``--expect`` pair or whose defect is not in DEFECTS."""
        extra = (f"-DCUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION={libcudf_version}",
                 f"-DCUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS={fixed}")
        found = {}
        for test in self.configure("2026.3.0", extra):
            name, command = test["name"], test.get("command") or []
            if not re.fullmatch(r"cugeo_geometry_cudf_libcudf_defect_(?!check_test|reproducers).+", name):
                continue
            defects, expects = self.option(command, "--defect"), self.option(command, "--expect")
            self.assertEqual((len(defects), len(expects)), (1, 1), f"{name}: needs one --defect and one --expect: "
                             f"{command}")
            self.assertEqual(name, f"cugeo_geometry_cudf_libcudf_defect_{defects[0]}", command)
            found[defects[0]] = expects[0]
        self.assertEqual(set(found), DEFECTS, "the module's defect entries are not the defects this test lists")
        return found

    @staticmethod
    def option(command: list[str], flag: str) -> list[str]:
        return [command[index + 1] for index, word in enumerate(command[:-1]) if word == flag]

    def assert_expectations(self, libcudf_version: str, fixed_by_version: bool, fixed: str = "") -> None:
        expected = {defect: "fixed" if (fixed_by_version and defect in FIXED_BY_VERSION) or defect in fixed.split(";")
                    else "present" for defect in DEFECTS}
        self.assertEqual(self.expectations(libcudf_version, fixed), expected,
                         f"libcudf {libcudf_version}, CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS={fixed!r}")

    def test_a_libcudf_below_the_fix_version_expects_every_defect_present(self) -> None:
        self.assert_expectations("26.08.01", fixed_by_version=False)

    def test_a_libcudf_at_or_above_the_fix_version_expects_that_defect_fixed(self) -> None:
        for version in ("26.10.0", "26.10.00", "26.12.00"):
            with self.subTest(version=version):
                self.assert_expectations(version, fixed_by_version=True)

    def test_an_unresolved_libcudf_version_expects_every_defect_present(self) -> None:
        self.assert_expectations("unavailable", fixed_by_version=False)

    def test_the_fixed_defects_variable_adds_a_defect_below_its_fix_version(self) -> None:
        self.assert_expectations("26.08.01", fixed_by_version=False,
                                 fixed="minmax-allocation-failure;scalar-replace-null-payload")

    def test_the_entries_are_the_same_under_every_sanitizer(self) -> None:
        names = {version: set(self.entries(version)) for version in ("2026.3.0", "2026.2.1", None)}
        self.assertEqual(names["2026.2.1"], names["2026.3.0"])
        self.assertEqual(names[None], names["2026.3.0"])

    def test_source_rejection_copy_waives_only_complete_attributed_output(self) -> None:
        entry = self.entries("2026.3.0")[SOURCE_INITCHECK]
        banner = "========= COMPUTE-SANITIZER\n"
        summary = "========= ERROR SUMMARY: 4 errors\n"
        observed = banner + SOURCE_COPY_REPORT * 4 + SOURCE_COPY_COMPLETE + summary
        clean = banner + SOURCE_COPY_COMPLETE + "========= ERROR SUMMARY: 0 errors\n"
        cases = {
            "attributed": (observed, 9, 77),
            "clean": (clean, 0, 0),
            "wrong status": (observed, 1, 1),
            "missing completion": (observed.replace(SOURCE_COPY_COMPLETE, ""), 9, 9),
            "missing summary": (observed.replace(summary, ""), 9, 9),
            "different count": (observed.replace("4 errors", "5 errors"), 9, 9),
            "different extent": (observed.replace("size 64 bytes", "size 8 bytes"), 9, 9),
            "different caller": (observed.replace("source_rejection_encoding((anonymous", "other((anonymous"), 9, 9),
            "mixed report": (observed.replace(summary, "========= Uninitialized __global__ memory read of size 4 bytes\n"
                                                "=========     at cugeo_kernel\n" + summary), 9, 9),
        }
        for label, (output, status, expected) in cases.items():
            with self.subTest(label=label):
                self.sanitizer.write_text("#!/bin/sh\ncat <<'REPORT'\n" + output + f"REPORT\nexit {status}\n")
                ran = subprocess.run(entry["command"], capture_output=True, text=True)
                self.assertEqual(ran.returncode, expected, ran.stdout + ran.stderr)
                self.assertEqual("SANITIZER EXTERNAL DEFECT WAIVED: " in ran.stdout, expected == 77)
                if expected == 77:
                    self.assertIn("SANITIZER EXTERNAL DEFECT WAIVED: " + SOURCE_EXTERNAL_DEFECT + ":", ran.stdout)

    def test_scalar_replacement_entries_keep_their_input_partition(self) -> None:
        entries = {test["name"]: test["command"] for test in self.configure("2026.3.0")}
        for suffix, case in (("null_payload", "scalar-replace-null-payload"),
                             ("null_scalar", "scalar-replace-null-scalar")):
            name = f"cugeo_geometry_cudf_libcudf_scalar_replace_{suffix}"
            self.assertEqual(entries[name], [NATIVE, case])
            self.assertEqual(entries[name + "_memcheck"],
                             ["/bin/sh", str(RUNNER), str(self.sanitizer), "--tool", "memcheck",
                              "--error-exitcode", "9", NATIVE, case])
        self.assertEqual(entries["cugeo_geometry_cudf_libcudf_defect_scalar-replace-null-payload"][-2:],
                         [NATIVE, "scalar-replace-null-payload"])
        self.assertNotIn("cugeo_geometry_cudf_libcudf_defect_scalar-replace-null-scalar", entries)


if __name__ == "__main__":
    unittest.main()
