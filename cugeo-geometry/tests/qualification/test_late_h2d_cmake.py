# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of backends/cuda/cmake/LateH2dTests.cmake and the RunLateH2d.cmake runner its entries run under:
ctest grades an entry by the test's exit status and the runner's proof check, never by text the test prints. An
entry registered with SKIP_EXIT 77 is skipped only when the test exits 77 after a line that starts with "SKIP ",
and ctest shows that line; a test that exits 77 without one, prints one and exits otherwise, or exits 77 under an
entry without SKIP_EXIT fails. A test that exits 0 passes only with a proof that a write was delayed; under an
entry with FORWARDER and FORWARDED, only with a proof that a copy forwarded from that origin was delayed, whatever
writes of its own were. The runner itself fails a declared skip too, so an entry without the module's skip
expression reports it failed.

Each case configures a fixture project whose cugeo_geometry_cuda_late_h2d_copies and forwarding shim are empty shared
libraries and whose tests are shell scripts, registers them through the module, and runs ctest.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "backends/cuda/cmake/LateH2dTests.cmake"
CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"

SKIP_LINE = "SKIP the CUDA driver 12.8 does not support cudaMemcpyWithAttributesAsync and cuMemcpyWithAttributesAsync"
PROOF = 'printf "delayed 1\\n" > "$CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF"'
FORWARDED_PROOF = 'printf "delayed 0\\nforwarded libcudf 2 1\\n" > "$CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF"'
UNDELAYED_PROOF = 'printf "delayed 3\\nforwarded libcudf 2 0\\n" > "$CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF"'
OTHER_ORIGIN_PROOF = 'printf "delayed 0\\nforwarded other 2 1\\n" > "$CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF"'
FORWARD = "FORWARDER forwarder FORWARDED libcudf"
# Shell bodies of the fixture's tests, by target name.
CHILDREN = {
    "skips": f'echo "{SKIP_LINE}"\nexit 77',
    "skip_text_then_fails": f'echo "{SKIP_LINE}"\nexit 1',
    "silent_77": "exit 77",
    "skip_text_inside_a_line_then_77": f'echo "probe: {SKIP_LINE}"\nexit 77',
    "skip_text_then_passes": f'echo "{SKIP_LINE}"\n{PROOF}\nexit 0',
    "passes": f"{PROOF}\nexit 0",
    "passes_without_proof": "exit 0",
    "forwards": f"{FORWARDED_PROOF}\nexit 0",
    "forwards_undelayed": f"{UNDELAYED_PROOF}\nexit 0",
    "forwards_from_another_origin": f"{OTHER_ORIGIN_PROOF}\nexit 0",
}
# Test name -> (target, registration options, ctest result).
ENTRIES = {
    "skips": ("skips", "SKIP_EXIT 77", "Skipped"),
    "skip_text_then_fails": ("skip_text_then_fails", "SKIP_EXIT 77", "Failed"),
    "silent_77": ("silent_77", "SKIP_EXIT 77", "Failed"),
    "skip_text_inside_a_line_then_77": ("skip_text_inside_a_line_then_77", "SKIP_EXIT 77", "Failed"),
    "skip_text_then_passes": ("skip_text_then_passes", "SKIP_EXIT 77", "Passed"),
    "skips_without_skip_exit": ("skips", "", "Failed"),
    "passes": ("passes", "SKIP_EXIT 77", "Passed"),
    "passes_without_proof": ("passes_without_proof", "SKIP_EXIT 77", "Failed"),
    "forwards": ("forwards", FORWARD, "Passed"),
    "forwards_without_forwarder": ("forwards", "", "Failed"),
    "forwards_undelayed": ("forwards_undelayed", FORWARD, "Failed"),
    "forwards_from_another_origin": ("forwards_from_another_origin", FORWARD, "Failed"),
    "passes_with_forwarder": ("passes", FORWARD, "Failed"),
}

PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture C)
    enable_testing()
    add_library(cugeo_geometry_cuda_late_h2d_copies SHARED empty.c)
    add_library(forwarder SHARED empty.c)
    include("{module}")
    {targets}
    {entries}
    """)

RESULT = re.compile(r"Test +#\d+: (\S+) \.*\s*\**(Passed|Skipped|Failed)")


class LateH2dRegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        source = self.work / "source"
        source.mkdir()
        (source / "empty.c").write_text("int cugeo_geometry_cuda_late_h2d_fixture;\n")
        targets = []
        for name, body in CHILDREN.items():
            script = self.work / f"{name}.sh"
            script.write_text(f"#!/bin/sh\n{body}\n")
            script.chmod(0o755)
            targets.append(f'add_executable({name} IMPORTED)\n'
                           f'set_target_properties({name} PROPERTIES IMPORTED_LOCATION "{script}")')
        entries = [f"cugeo_geometry_cuda_late_h2d_test({name} {target} {options} LABELS fixture TIMEOUT 60)"
                   for name, (target, options, _) in ENTRIES.items()]
        (source / "CMakeLists.txt").write_text(PROJECT.format(module=MODULE, targets="\n".join(targets),
                                                              entries="\n".join(entries)))
        build = self.build = self.work / "build"
        for command in ([CMAKE, "-S", str(source), "-B", str(build)], [CMAKE, "--build", str(build)]):
            done = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        ran = subprocess.run([CTEST, "--test-dir", str(build), "-V"], capture_output=True, text=True)
        self.output = ran.stdout
        self.results = dict(RESULT.findall(ran.stdout))

    def test_each_entry_is_graded_by_exit_status_and_proof(self) -> None:
        self.assertEqual(self.results, {name: result for name, (_, _, result) in ENTRIES.items()}, self.output)

    def test_a_skip_shows_the_test_s_reason(self) -> None:
        number = re.search(r"Start +(\d+): skips$", self.output, re.MULTILINE)
        self.assertIsNotNone(number, self.output)
        shown = re.search(rf"^{number.group(1)}: " + re.escape(SKIP_LINE) + "$", self.output, re.MULTILINE)
        self.assertIsNotNone(shown, self.output)

    def test_the_runner_fails_a_declared_skip_and_leads_with_its_line(self) -> None:
        listing = subprocess.run([CTEST, "--test-dir", str(self.build), "--show-only=json-v1"], capture_output=True,
                                 text=True, check=True)
        command = next(test["command"] for test in json.loads(listing.stdout)["tests"] if test["name"] == "skips")
        ran = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertEqual(ran.stdout, "")
        self.assertTrue(ran.stderr.startswith(SKIP_LINE + "\n"), ran.stderr)


if __name__ == "__main__":
    unittest.main()
