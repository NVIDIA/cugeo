# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of backends/cudf/cmake/KnnAverageSanitizerTests.cmake: the KNN AVG sanitizer ctests and the KNN
top-k stage index memcheck run the compute-sanitizer over their binary, except the two memcheck entries of the TopK
binary and the stage index memcheck, which runs the same kernel, on a CUDA compiler of 13.2 or newer with an
architecture of 103. There they are a stub that prints a SKIP line naming the defect (compute-sanitizer memcheck
stops cub::DeviceTopK with an illegal instruction on sm_103 code) and the CUDA compiler version, and exits 77, and
ctest reports them skipped. The other entries run the sanitizer in every case, and the nightly ones keep their tier.
The stage index memcheck runs with --leak-check full and libcudf's pinned pool sizes 0. Under a sanitizer older
than ComputeSanitizer.cmake's floor every entry, the stubs included, fails with its refusal.

Each case configures a fixture project whose KNN AVG binaries are shell scripts and whose compute-sanitizer is a
stand-in that records its arguments and prints a clean summary, registers the entries through the module with a
compiler version and architectures, and reads the registration and the ctest results.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "backends/cudf/cmake/KnnAverageSanitizerTests.cmake"
SANITIZER_MODULE = ROOT / "backends/cuda/cmake/ComputeSanitizer.cmake"
RUNNER = ROOT / "backends/cuda/cmake/run_compute_sanitizer.sh"
CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"

PREFIX = "cugeo_geometry_cudf_live_point_region_knn_average_"
TOP_K = f"{PREFIX}top_k_test"
ORDER = f"{PREFIX}order_test"
INDEX = "cugeo_geometry_cudf_live_stage_knn_top_k_index_test"
INDEX_MEMCHECK = f"{INDEX}_memcheck"
# Entry name -> (binary, sanitizer options, extra arguments).
ENTRIES = {
    f"{PREFIX}top_k_test_memcheck": (TOP_K, ["--tool", "memcheck"], []),
    f"{PREFIX}top_k_test_racecheck": (TOP_K, ["--tool", "racecheck"], []),
    f"{PREFIX}top_k_test_synccheck": (TOP_K, ["--tool", "synccheck"], []),
    f"{PREFIX}order_test_memcheck": (ORDER, ["--tool", "memcheck"], []),
    f"{PREFIX}order_test_racecheck": (ORDER, ["--tool", "racecheck"], []),
    f"{PREFIX}order_test_synccheck": (ORDER, ["--tool", "synccheck"], []),
    f"{PREFIX}top_k_tolerance_test_memcheck": (TOP_K, ["--tool", "memcheck"], ["--tolerance"]),
    INDEX_MEMCHECK: (INDEX, ["--tool", "memcheck", "--leak-check", "full"], []),
}
DEFECT_ENTRIES = {f"{PREFIX}top_k_test_memcheck", f"{PREFIX}top_k_tolerance_test_memcheck", INDEX_MEMCHECK}
# A --leak-check full entry runs with libcudf's pinned pool sizes 0, so the pool's reservation is not reported leaked.
PINNED_POOL_OFF = ["LIBCUDF_PINNED_POOL_SIZE=0", "LIBCUDF_PINNED_POOL_MAX_SIZE=0"]
NIGHTLY = {f"{PREFIX}top_k_test_racecheck", f"{PREFIX}order_test_memcheck", f"{PREFIX}order_test_racecheck",
           f"{PREFIX}top_k_tolerance_test_memcheck"}
DEFECT = "compute-sanitizer memcheck stops cub::DeviceTopK with an illegal instruction on sm_103 code from nvcc"

PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    include("{sanitizer_module}")
    include("{module}")
    {targets}
    cugeo_geometry_cudf_knn_average_sanitizer_tests(CUDA_VERSION "${{FIXTURE_CUDA_VERSION}}"
                                             ARCHITECTURES ${{FIXTURE_ARCHITECTURES}})
    """)

RESULT = re.compile(r"Test +#\d+: (\S+) \.*\s*\**(Passed|Skipped|Failed)")
NO_SEARCH = (f"-DCMAKE_MAKE_PROGRAM={shutil.which('make') or 'make'}",
             "-DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF", "-DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF",
             "-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=OFF", "-DCMAKE_FIND_USE_CMAKE_PATH=OFF")

# (CUDA compiler version, architectures): the compiler carries the BSYNC workaround from 13.2, and only sm_103
# code from it trips the defect.
OUTSIDE = [("13.0.88", "103"), ("13.1.115", "103"), ("13.1.115", "100;103"), ("13.4.92", "89"),
           ("13.4.92", "100;120"), ("13.4.92", "89;100f;120a")]
INSIDE = [("13.2.51", "103"), ("13.4.92", "103"), ("13.4.92", "89;103"), ("13.4.92", "100;103a"),
          ("13.4.92", "103-real")]


class KnnAverageSanitizerRegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        source = self.work / "source"
        source.mkdir()
        targets = []
        self.binaries = {}
        for binary in (TOP_K, ORDER, INDEX):
            script = self.work / f"{binary}.sh"
            script.write_text("#!/bin/sh\nexit 0\n")
            script.chmod(0o755)
            self.binaries[binary] = str(script)
            targets.append(f'add_executable({binary} IMPORTED)\n'
                           f'set_target_properties({binary} PROPERTIES IMPORTED_LOCATION "{script}")')
        (source / "CMakeLists.txt").write_text(PROJECT.format(sanitizer_module=SANITIZER_MODULE, module=MODULE,
                                                              targets="\n".join(targets)))
        self.sanitizer = self.work / "compute-sanitizer"
        self.sanitizer.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then echo "Version 2026.3.0"; exit 0; fi\n'
                                  f'echo "$@" >> "{self.work}/runs"\n'
                                  'echo "========= ERROR SUMMARY: 0 errors"\nexit 0\n')
        self.sanitizer.chmod(0o755)

    def configure(self, cuda_version: str, architectures: str) -> dict[str, dict]:
        """Configure the fixture and return each registered test, by name, as ctest's json-v1 lists it."""
        tree = self.work / "build"
        shutil.rmtree(tree, ignore_errors=True)
        (self.work / "runs").unlink(missing_ok=True)
        configured = subprocess.run([CMAKE, "-S", str(self.work / "source"), "-B", str(tree), *NO_SEARCH,
                                     f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={self.sanitizer}",
                                     f"-DFIXTURE_CUDA_VERSION={cuda_version}",
                                     f"-DFIXTURE_ARCHITECTURES={architectures}"], capture_output=True, text=True)
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
        listing = subprocess.run([CTEST, "--test-dir", str(tree), "--show-only=json-v1"], capture_output=True,
                                 text=True, check=True)
        return {test["name"]: test for test in json.loads(listing.stdout)["tests"]}

    def run_tests(self) -> dict[str, str]:
        ran = subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "-V"], capture_output=True, text=True,
                             env=os.environ | {"CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY": "0"})
        self.output = ran.stdout
        return dict(RESULT.findall(ran.stdout))

    def sanitizer_command(self, name: str) -> list[str]:
        binary, options, extra = ENTRIES[name]
        return ["/bin/sh", str(RUNNER), str(self.sanitizer), *options, "--error-exitcode", "9",
                self.binaries[binary], *extra]

    @staticmethod
    def properties(test: dict) -> dict:
        return {item["name"]: item["value"] for item in test.get("properties", [])}

    def assert_runs_the_sanitizer(self, tests: dict[str, dict], name: str) -> None:
        self.assertEqual(tests[name]["command"], self.sanitizer_command(name))
        properties = self.properties(tests[name])
        self.assertNotIn("SKIP_RETURN_CODE", properties)
        self.assertTrue(properties.get("RUN_SERIAL"))
        if name == INDEX_MEMCHECK:
            self.assertEqual(properties.get("ENVIRONMENT"), PINNED_POOL_OFF)

    def assert_labels(self, tests: dict[str, dict]) -> None:
        for name in ENTRIES:
            labels = self.properties(tests[name])["LABELS"]
            expected = (["gpu", "sanitizer"] if name == INDEX_MEMCHECK else ["gpu", "q12", "sanitizer"]) + (
                ["tier:nightly"] if name in NIGHTLY else [])
            self.assertEqual(labels, expected, name)

    def test_outside_the_defect_every_entry_runs_the_sanitizer(self) -> None:
        for cuda_version, architectures in OUTSIDE:
            with self.subTest(cuda_version=cuda_version, architectures=architectures):
                tests = self.configure(cuda_version, architectures)
                self.assertEqual(set(tests), set(ENTRIES))
                for name in ENTRIES:
                    self.assert_runs_the_sanitizer(tests, name)
                self.assert_labels(tests)
                self.assertEqual(self.run_tests(), dict.fromkeys(ENTRIES, "Passed"), self.output)
                self.assertEqual(sorted((self.work / "runs").read_text().splitlines()),
                                 sorted(" ".join(self.sanitizer_command(name)[3:]) for name in ENTRIES))

    def test_inside_the_defect_only_the_top_k_memchecks_skip_naming_the_issue(self) -> None:
        for cuda_version, architectures in INSIDE:
            with self.subTest(cuda_version=cuda_version, architectures=architectures):
                tests = self.configure(cuda_version, architectures)
                self.assertEqual(set(tests), set(ENTRIES))
                for name in DEFECT_ENTRIES:
                    command = tests[name]["command"]
                    self.assertEqual(command[:2], ["/bin/sh", "-c"], name)
                    self.assertRegex(command[2],
                                     rf'^echo "SKIP {re.escape(DEFECT)} {re.escape(cuda_version)}" && exit 77$')
                    self.assertEqual(self.properties(tests[name]).get("SKIP_RETURN_CODE"), 77, name)
                for name in set(ENTRIES) - DEFECT_ENTRIES:
                    self.assert_runs_the_sanitizer(tests, name)
                self.assert_labels(tests)
                results = self.run_tests()
                self.assertEqual(results, {name: "Skipped" if name in DEFECT_ENTRIES else "Passed"
                                           for name in ENTRIES}, self.output)
                self.assertEqual(sorted((self.work / "runs").read_text().splitlines()),
                                 sorted(" ".join(self.sanitizer_command(name)[3:])
                                        for name in set(ENTRIES) - DEFECT_ENTRIES))
                for name in DEFECT_ENTRIES:
                    self.assertRegex(self.output, rf"(?m)^\d+: SKIP {re.escape(DEFECT)} \S+$")

    def test_under_the_sanitizer_floor_every_entry_fails_with_the_refusal(self) -> None:
        # ComputeSanitizer.cmake refuses sanitizers older than 2026.2.1; the TopK stubs must not turn that into a skip.
        self.sanitizer.write_text(self.sanitizer.read_text().replace("Version 2026.3.0", "Version 2026.1.1"))
        refusal = re.escape(f"SANITIZER VERSION REFUSED: {self.sanitizer} is version 2026.1.1, and sanitizer "
                            "ctests need 2026.2.1 or newer")
        for cuda_version, architectures in (INSIDE[0], OUTSIDE[0]):
            with self.subTest(cuda_version=cuda_version, architectures=architectures):
                self.configure(cuda_version, architectures)
                self.assertEqual(self.run_tests(), dict.fromkeys(ENTRIES, "Failed"), self.output)
                self.assertEqual(len(re.findall(rf"(?m)^\d+: {refusal}", self.output)), len(ENTRIES), self.output)
                self.assertNotRegex(self.output, r"(?m)^\d+: SKIP ")
                self.assertFalse((self.work / "runs").exists())


if __name__ == "__main__":
    unittest.main()
