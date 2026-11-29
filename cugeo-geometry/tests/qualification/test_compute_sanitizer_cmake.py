# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of backends/cuda/cmake/ComputeSanitizer.cmake: sanitizer ctests exist on every host; only the
skip stub that replaces an absent or too-old sanitizer skips (exit 77), a real sanitizer's exit 77 fails without a
matching external-defect waiver, and a
found sanitizer whose version probe fails stops the configure. Through run_compute_sanitizer.sh, a run passes
only with status 0 and one clean summary; a run that failed to attach to the device is repeated once and, attaching
again in vain, fails with exit 75; any other run keeps its nonzero status, or fails with 76 when it exited 0, and is
never repeated; a run that a signal ended prints the backtrace of every thread of the core it left, or a line that
says why there is none; a run whose output cannot be recorded fails with 70. A test that names an external defect skips
only when its status and signatures match, its diagnostics are recognized, and its one summary, of its tool's kind,
counts exactly the reports it printed.

Each case configures a fixture project with a fake sanitizer script, or none, and runs its ctests or the command a
ctest registers.
"""

from __future__ import annotations

import functools
import json
import os
import re
import resource
import signal
import shutil
import subprocess
import tempfile
import textwrap
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The core_pattern the runner reads: CUGEO_GEOMETRY_CUDA_SANITIZER_CORE_PATTERN_FILE when set, so the suite can run
# under another pattern than the host's.
CORE_PATTERN = Path(os.environ.get("CUGEO_GEOMETRY_CUDA_SANITIZER_CORE_PATTERN_FILE",
                                   "/proc/sys/kernel/core_pattern")).read_text().strip()
# Whether the runner claims cores under that pattern: a plain file name in the working directory.
CLAIMED = bool(CORE_PATTERN) and not CORE_PATTERN.startswith("|") and "/" not in CORE_PATTERN
CLAIMED_SKIP = f"core_pattern {CORE_PATTERN!r} is not a plain file name, so the runner claims no core"
# An ELF header with the core file type and nothing else: is_core accepts it, cuda-gdb cannot read it.
CORE_HEADER = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x04\x00"


def core_name(tag: str) -> str:
    """The file name CORE_PATTERN gives a core, with `tag` for each %-specifier (appended when there is none)."""
    return re.sub(r"%[%a-zA-Z]", tag, CORE_PATTERN) if "%" in CORE_PATTERN else CORE_PATTERN + tag


def core_of(command: list[str], **options) -> bytes:
    """The core the kernel writes for `command`, which a SIGSEGV ends, whatever the host names it; the tests that
    need one fail when the host writes none into the working directory."""
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(command, cwd=work, check=False, **options,
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (resource.RLIM_INFINITY,) * 2))
        cores = [path for path in Path(work).iterdir() if path.read_bytes()[:4] == b"\x7fELF"]
        if len(cores) != 1:
            raise AssertionError(f"the host wrote {len(cores)} core files for a SIGSEGV into its working directory "
                                 f"(kernel.core_pattern {Path('/proc/sys/kernel/core_pattern').read_text().strip()!r})")
        return cores[0].read_bytes()


@functools.cache
def foreign_core() -> bytes:
    """A core of /bin/sh, an executable no run of the fixture runs."""
    return core_of(["/bin/sh", "-c", "kill -SEGV $$"])
MODULE = ROOT / "backends/cuda/cmake/ComputeSanitizer.cmake"
CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"

PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    include("{module}")
    cugeo_geometry_cuda_sanitizer_command(_newer MIN_VERSION 2026.3)
    add_test(NAME plain_memcheck COMMAND ${{CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND}} --tool memcheck run)
    add_test(NAME newer_initcheck COMMAND ${{_newer}} --tool initcheck run)
    add_test(NAME unlabelled COMMAND /bin/sh -c "exit 77")
    set_tests_properties(plain_memcheck newer_initcheck PROPERTIES LABELS "gpu;sanitizer")
    if(_newer_SKIPS)
      set_tests_properties(newer_initcheck PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_subdirectory(nested)
    cugeo_geometry_cuda_sanitizer_skips("${{CMAKE_CURRENT_SOURCE_DIR}}")
    """)

NESTED = textwrap.dedent("""\
    add_test(NAME nested_racecheck COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool racecheck --error-exitcode 9 run)
    set_tests_properties(nested_racecheck PROPERTIES LABELS "sanitizer")
    """)
RACECHECK_RUN = "--tool racecheck --error-exitcode 9 run"

# Runs as compute-sanitizer 2026.3.0 prints them.
ATTACH_FAILURE = """\
========= COMPUTE-SANITIZER
========= Error: Device not supported. Please refer to the "Supported Devices" section of the sanitizer documentation
=========\x20
geojson_read: ok
========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)
"""
ATTACH_FAILURE_MEMCHECK = """\
========= COMPUTE-SANITIZER
========= Error: Device not supported. Please refer to the "Supported Devices" section of the sanitizer documentation
=========\x20
========= ERROR SUMMARY: 1 error
"""
HAZARD = """\
========= COMPUTE-SANITIZER
========= Error: Race reported between Write access at k(int *, int)+0x80
=========     and Read access at k(int *, int)+0x1b0 [1024 hazards]
=========\x20
race_probe: race no error
========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)
"""
CLEAN = """\
========= COMPUTE-SANITIZER
race_probe: clean no error
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
"""
CLEAN_MEMCHECK = """\
========= COMPUTE-SANITIZER
geojson_read: ok
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
"""
ATTACH_LINE = ATTACH_FAILURE.splitlines()[1]
# A target that exited nonzero, and one that a signal ended, with no finding: the sanitizer exits with the
# target's status, or with the signal's number.
TARGET_EXITED = CLEAN_MEMCHECK.replace("========= LEAK", "========= Target application returned an error\n========= LEAK")
TARGET_SIGNALED = TARGET_EXITED.replace("geojson_read: ok\n", "geojson_read: ok\n"
                                        "========= Error: process didn't terminate successfully\n")
HAZARD_LINES = "".join(line + "\n" for line in HAZARD.splitlines()[1:4])
HAZARD_WARNING = HAZARD.replace("Error: Race", "Warning: Race") \
    .replace("(1 error, 0 warnings)", "(0 errors, 1 warning)")
ATTACH_FAILURE_AND_HAZARD = ATTACH_FAILURE.replace("geojson_read: ok\n", HAZARD_LINES) \
    .replace("(1 error, 0 warnings)", "(2 errors, 0 warnings)")
ATTACH_FAILURE_AND_WARNING = ATTACH_FAILURE \
    .replace("geojson_read: ok\n", HAZARD_LINES.replace("Error: Race", "Warning: Race")) \
    .replace("(1 error, 0 warnings)", "(1 error, 1 warning)")
UNSUMMARIZED = ATTACH_FAILURE.rsplit("=========", 1)[0]
# Two summaries, either order: neither the first nor the last alone decides.
ATTACH_THEN_HAZARD_SUMMARIES = ATTACH_FAILURE + HAZARD
HAZARD_THEN_ATTACH_SUMMARIES = HAZARD + ATTACH_FAILURE
# An attach error line counts only at the start of a line.
MARKER_AFTER_TEXT = ATTACH_FAILURE.replace(ATTACH_LINE, "client: " + ATTACH_LINE)
MARKER_INDENTED = ATTACH_FAILURE.replace(ATTACH_LINE, "  " + ATTACH_LINE)
# A summary counts only as the whole line.
ATTACH_SUMMARY_SUFFIXED = ATTACH_FAILURE_MEMCHECK.replace("1 error\n", "1 error (and more)\n")
CLEAN_SUFFIXED = CLEAN_MEMCHECK.replace("0 errors\n", "0 errors (and more)\n")
# A clean summary beside one the runner cannot read is not one clean summary.
CLEAN_AND_UNREAD_SUMMARY = CLEAN_MEMCHECK.replace("geojson_read: ok\n", "========= ERROR SUMMARY: 1 error (and more)\n")
# Client text that quotes a summary is not a summary.
CLEAN_QUOTING_A_SUMMARY = CLEAN_MEMCHECK.replace("geojson_read: ok\n", "client: ========= ERROR SUMMARY: 1 error\n")
# A diagnostic line beside a summary with no error: the racecheck warning that its results may be incorrect
# (Compute Sanitizer documentation, "Racecheck support for cuda::barrier"), or any line the runner does not know.
BARRIER_WARNING = ("========= Warning: Detected overflow of tracked cuda::barrier structures. "
                   "Results might be incorrect. Try using --num-cuda-barriers to fix the issue\n")
CLEAN_AND_WARNING = CLEAN.replace("race_probe:", BARRIER_WARNING + "race_probe:")
ATTACH_FAILURE_AND_BARRIER_WARNING = ATTACH_FAILURE.replace("geojson_read:", BARRIER_WARNING + "geojson_read:")
CLEAN_AND_UNKNOWN_DIAGNOSTIC = CLEAN.replace("race_probe:", "========= Unrecognized diagnostic\nrace_probe:")
CLEAN_AND_SEPARATOR = CLEAN.replace("race_probe:", "=========\x20\nrace_probe:")
# A hazard the summary counts as neither an error nor a warning.
HAZARD_COUNT_ONLY = CLEAN.replace("0 hazards displayed", "1 hazard displayed")
ATTACH_FAILURE_AND_HAZARD_COUNT = ATTACH_FAILURE.replace("1 hazard displayed", "2 hazards displayed")

RESULT = re.compile(r"Test +#\d+: (\S+) \.*\s*\**(Passed|Skipped|Failed)")
# A host compute-sanitizer is never found: the fixture sets the sanitizer or none.
NO_SEARCH = (f"-DCMAKE_MAKE_PROGRAM={shutil.which('make') or 'make'}",
             "-DCMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH=OFF", "-DCMAKE_FIND_USE_CMAKE_SYSTEM_PATH=OFF",
             "-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=OFF", "-DCMAKE_FIND_USE_CMAKE_PATH=OFF")


class ComputeSanitizerModuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        source = self.work / "source"
        (source / "nested").mkdir(parents=True)
        (source / "CMakeLists.txt").write_text(PROJECT.format(module=MODULE))
        (source / "nested/CMakeLists.txt").write_text(NESTED)
        self.tmp = self.work / "tmp"
        self.tmp.mkdir()
        self.sanitizer = self.work / "compute-sanitizer"
        self.own_cores: list[tuple[Path, Path]] = []
        delay = mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY": "0"})
        delay.start()
        self.addCleanup(delay.stop)

    def fake_sanitizer(self, version_body: str, exit_code: int = 0) -> Path:
        """A compute-sanitizer stand-in: runs `version_body` for --version; any other run is recorded, prints a
        clean memcheck summary and exits `exit_code`."""
        path = self.work / "compute-sanitizer"
        path.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then {version_body}; fi\n'
                        f'echo "$@" >> "{self.work}/runs"\necho "========= ERROR SUMMARY: 0 errors"\n'
                        f'exit {exit_code}\n')
        path.chmod(0o755)
        return path

    def scripted_sanitizer(self, *runs: tuple[str, int | str]) -> Path:
        """A compute-sanitizer stand-in whose n-th run prints the output of `runs[n]` and then exits its status:
        an integer, a signal name such as "TERM" that it sends itself, or "sleep" (sleep 3 s, then exit 0). It
        records its arguments, sources `self.work/during.sh` first when it exists, and prints "Version 2026.3.0" for
        --version. With FAKE_SANITIZER_CRASH set it ends itself with SIGSEGV first."""
        for index, (output, status) in enumerate(runs):
            (self.work / f"run{index}.out").write_text(output)
            (self.work / f"run{index}.status").write_text(str(status))
        path = self.work / "compute-sanitizer"
        path.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            [ -z "${{FAKE_SANITIZER_CRASH-}}" ] || kill -s SEGV $$
            if [ "$1" = --version ]; then echo "Version 2026.3.0"; exit 0; fi
            echo "$@" >> "{self.work}/runs"
            n=$(($(wc -l < "{self.work}/runs") - 1))
            [ ! -f "{self.work}/during.sh" ] || . "{self.work}/during.sh"
            cat "{self.work}/run$n.out"
            status=$(cat "{self.work}/run$n.status")
            case $status in
              sleep) sleep 3; exit 0 ;;
              [A-Z]*) kill -s "$status" $$ ;;
            esac
            exit "$status"
            """))
        path.chmod(0o755)
        return path

    def registered(self, name: str) -> list[str]:
        """The command ctest registers for test `name`."""
        listing = subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "--show-only=json-v1"],
                                 capture_output=True, text=True, check=True)
        return next(test["command"] for test in json.loads(listing.stdout)["tests"] if test["name"] == name)

    def run_registered(self, name: str, **options) -> subprocess.CompletedProcess:
        """Run the command ctest registers for test `name`, as ctest runs it, in `self.work` (where the cores of a
        signalled run land) with TMPDIR set to `self.tmp`."""
        options = {"cwd": self.work, "env": os.environ | {"TMPDIR": str(self.tmp)}} | options
        return subprocess.run(self.registered(name), capture_output="stdout" not in options, text=True, **options)

    def configure(self, *options: str) -> subprocess.CompletedProcess:
        tree = self.work / "build"
        shutil.rmtree(tree, ignore_errors=True)
        return subprocess.run([CMAKE, "-S", str(self.work / "source"), "-B", str(tree), *NO_SEARCH, *options],
                              capture_output=True, text=True)

    def run_tests(self, *options: str) -> dict[str, str]:
        """Configure the fixture, run its ctests, and return each test's result: Passed, Skipped or Failed."""
        configured = self.configure(*options)
        self.assertEqual(configured.returncode, 0, configured.stderr)
        ran = subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "-V"], capture_output=True, text=True)
        self.output = ran.stdout
        return dict(RESULT.findall(ran.stdout))

    def test_without_a_sanitizer_every_sanitizer_test_skips_with_its_reason(self) -> None:
        results = self.run_tests()
        self.assertEqual(results, {"plain_memcheck": "Skipped", "newer_initcheck": "Skipped",
                                   "unlabelled": "Failed", "nested_racecheck": "Skipped"}, self.output)
        self.assertIn("SKIP compute-sanitizer not found, set CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER", self.output)
        self.assertFalse((self.work / "runs").exists())

    def test_a_sanitizer_older_than_a_minimum_skips_only_that_test(self) -> None:
        sanitizer = self.fake_sanitizer('echo "Version 2026.2.1"; exit 0')
        results = self.run_tests(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
        self.assertEqual(results, {"plain_memcheck": "Passed", "newer_initcheck": "Skipped",
                                   "unlabelled": "Failed", "nested_racecheck": "Passed"}, self.output)
        self.assertIn(f"SKIP {sanitizer} is version 2026.2.1, and this ctest needs 2026.3 or newer", self.output)
        self.assertEqual(sorted((self.work / "runs").read_text().splitlines()),
                         ["--tool memcheck run", RACECHECK_RUN])

    def test_a_sanitizer_older_than_the_floor_fails_every_sanitizer_test_without_running(self) -> None:
        # 2026.1.1 reports memcheck errors on correct cp.async.bulk copies (ComputeSanitizer.cmake).
        sanitizer = self.fake_sanitizer('echo "Version 2026.1.1"; exit 0')
        results = self.run_tests(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
        self.assertEqual(results, {"plain_memcheck": "Failed", "newer_initcheck": "Failed",
                                   "unlabelled": "Failed", "nested_racecheck": "Failed"}, self.output)
        refusal = re.escape(f"SANITIZER VERSION REFUSED: {sanitizer} is version 2026.1.1, and sanitizer ctests "
                            "need 2026.2.1 or newer")
        self.assertEqual(len(re.findall(rf"^\d+: {refusal}", self.output, re.M)), 3, self.output)
        self.assertFalse((self.work / "runs").exists())

    def test_a_new_enough_sanitizer_runs_every_test(self) -> None:
        sanitizer = self.fake_sanitizer('echo "Version 2026.3.0"; exit 0')
        results = self.run_tests(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
        self.assertEqual(results, {"plain_memcheck": "Passed", "newer_initcheck": "Passed",
                                   "unlabelled": "Failed", "nested_racecheck": "Passed"}, self.output)
        self.assertEqual(len((self.work / "runs").read_text().splitlines()), 3)

    def test_the_version_is_read_from_compute_sanitizers_own_banner(self) -> None:
        sanitizer = self.fake_sanitizer('printf "NVIDIA (R) Compute Sanitizer\\nVersion 2026.3.0.0 (build 38855100) '
                                        '(public-release)\\n"; exit 0')
        results = self.run_tests(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
        self.assertEqual(results, {"plain_memcheck": "Passed", "newer_initcheck": "Passed",
                                   "unlabelled": "Failed", "nested_racecheck": "Passed"}, self.output)

    def test_a_real_sanitizer_that_exits_77_fails(self) -> None:
        for version in ("2026.3.0", "2026.2.1"):
            with self.subTest(version=version):
                sanitizer = self.fake_sanitizer(f'echo "Version {version}"; exit 0', exit_code=77)
                results = self.run_tests(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
                self.assertEqual(results["plain_memcheck"], "Failed", self.output)
                self.assertEqual(results["nested_racecheck"], "Failed", self.output)
                self.assertEqual(results["newer_initcheck"], "Failed" if version == "2026.3.0" else "Skipped",
                                 self.output)

    def scripted(self, *runs: tuple[str, int | str]) -> None:
        """Configure the fixture with `scripted_sanitizer(*runs)`."""
        (self.work / "runs").unlink(missing_ok=True)
        configured = self.configure(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={self.scripted_sanitizer(*runs)}")
        self.assertEqual(configured.returncode, 0, configured.stderr)

    def attach_case(self, *runs: tuple[str, int | str], test: str = "nested_racecheck",
                    **options) -> subprocess.CompletedProcess:
        """Configure the fixture with `scripted_sanitizer(*runs)` and run the registered `test`."""
        self.scripted(*runs)
        return self.run_registered(test, **options)

    def runs(self) -> list[str]:
        return (self.work / "runs").read_text().splitlines()

    def test_a_clean_run_passes_on_its_first_run(self) -> None:
        for output in (CLEAN, CLEAN_MEMCHECK, CLEAN_QUOTING_A_SUMMARY):
            with self.subTest(output=output):
                ran = self.attach_case((output, 0), (HAZARD, 9))
                self.assertEqual((ran.returncode, ran.stdout), (0, output))
                self.assertEqual(self.runs(), [RACECHECK_RUN])

    def test_a_finding_keeps_its_status_without_a_repeat(self) -> None:
        for output in (HAZARD, HAZARD_WARNING, ATTACH_FAILURE_AND_HAZARD, ATTACH_FAILURE_AND_WARNING, UNSUMMARIZED,
                       ATTACH_THEN_HAZARD_SUMMARIES, HAZARD_THEN_ATTACH_SUMMARIES, MARKER_AFTER_TEXT,
                       MARKER_INDENTED, ATTACH_SUMMARY_SUFFIXED, ATTACH_FAILURE_AND_BARRIER_WARNING,
                       ATTACH_FAILURE_AND_HAZARD_COUNT):
            with self.subTest(output=output):
                ran = self.attach_case((output, 9), (CLEAN, 0))
                self.assertEqual((ran.returncode, ran.stdout), (9, output))
                self.assertEqual(self.runs(), [RACECHECK_RUN])

    def test_an_attach_transcript_that_ended_otherwise_keeps_its_status_and_output(self) -> None:
        for status, expected in (("TERM", 128 + signal.SIGTERM), ("SEGV", 128 + signal.SIGSEGV), (139, 139),
                                 (1, 1)):
            with self.subTest(status=status):
                ran = self.attach_case((ATTACH_FAILURE, status), (CLEAN, 0))
                self.assertEqual(ran.returncode, expected, ran.stdout)
                self.assertTrue(ran.stdout.startswith(ATTACH_FAILURE), ran.stdout)
                self.assertEqual(self.runs(), [RACECHECK_RUN])

    def test_a_target_that_failed_alone_names_its_status_or_signal(self) -> None:
        for output, status, cause in ((TARGET_EXITED, 3, "the target exited 3"),
                                      (TARGET_SIGNALED, 6, r"signal 6 \(SIGABRT\) ended the target"),
                                      (TARGET_SIGNALED, 9, r"signal 9 \(SIGKILL\) ended the target")):
            with self.subTest(output=output, status=status):
                ran = self.attach_case((output, status), (CLEAN, 0), test="plain_memcheck")
                self.assertEqual(ran.returncode, status, ran.stdout)
                self.assertTrue(ran.stdout.startswith(output), ran.stdout)
                self.assertRegex(ran.stdout.splitlines()[-1], rf"^SANITIZER TARGET FAILED: .*: found no error; {cause}$")

    def crash(self, status: int | str, output: str = TARGET_SIGNALED, **options) -> subprocess.CompletedProcess:
        """Run a sanitizer that prints `output` and ends with `status`, as the target of a run: 11 with the
        target-signalled line, as compute-sanitizer reports a target a signal ended, or 128 + 11 for a sanitizer
        a signal ended itself. It makes the core of each executable planted."""
        self.scripted((output, status), (CLEAN, 0))
        self.make_planted_cores()
        return self.run_registered("plain_memcheck", **options)

    def make_planted_cores(self) -> None:
        for source, executable in self.own_cores:
            source.write_bytes(core_of([str(executable)], env=os.environ | {"FAKE_SANITIZER_CRASH": "1"}))

    def during(self, script: str) -> None:
        """Have the fake sanitizer run `script` (sh) during the run, before it prints and exits."""
        (self.work / "during.sh").write_text(script)

    def plant(self, tag: str, content: bytes | Path) -> Path:
        """Write `content`, or for an executable the core crash() makes of it (the fake sanitizer crashes with
        FAKE_SANITIZER_CRASH set), during the run to the working-directory file the core_pattern names for `tag`."""
        path = self.work / core_name(tag)
        source = self.work / f"planted.{tag}"
        if isinstance(content, Path):
            self.own_cores.append((source, content))
        else:
            source.write_bytes(content)
        with open(self.work / "during.sh", "a") as during:
            during.write(f'cp "{source}" "{path}"\n')
        return path

    def unrelated_core(self, path: Path) -> Path:
        """An ELF core file at `path`, written during the run, that a refused core_pattern must leave alone."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.work / "during.sh", "a") as during:
            during.write(f"cp \"{self.work}/planted.unrelated\" \"{path}\"\n")
        (self.work / "planted.unrelated").write_bytes(CORE_HEADER)
        return path

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_signalled_run_prints_every_thread_and_leaves_no_core(self) -> None:
        stale = self.work / core_name("stale")
        stale.write_bytes(CORE_HEADER)
        os.utime(stale, (1, 1))
        notes = self.plant("notes", b"not a core\n")
        program = self.plant("program", CORE_HEADER[:16] + b"\x02\x00")  # an ELF executable, not a core
        core = self.plant("crash", self.sanitizer)
        ran = self.crash(11)
        self.assertEqual(ran.returncode, 11, ran.stdout)
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE: signal 11 \(SIGSEGV\), core {re.escape(str(core))} of "
                                     rf"{re.escape(str(self.sanitizer))}, cuda-gdb thread apply all bt$")
        self.assertRegex(ran.stdout, r"(?m)^Thread 1 \(.*\):\n#0 ")
        self.assertNotIn("SANITIZER BACKTRACE UNAVAILABLE", ran.stdout)
        self.assertTrue(ran.stdout.startswith(TARGET_SIGNALED), ran.stdout)
        self.assertEqual((stale.exists(), notes.exists(), program.exists(), core.exists()), (True, True, True, False))

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_sanitizer_a_signal_ended_itself_leaves_a_backtrace(self) -> None:
        core = self.plant("crash", self.sanitizer)
        ran = self.crash(128 + signal.SIGSEGV, CLEAN_MEMCHECK)
        self.assertEqual(ran.returncode, 128 + signal.SIGSEGV, ran.stdout)
        self.assertRegex(ran.stdout, r"(?m)^SANITIZER BACKTRACE: signal 11 \(SIGSEGV\), core \S+ of /\S+, cuda-gdb thread apply all bt$")
        self.assertFalse(core.exists())

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_an_installed_sanitizer_a_signal_ended_itself_leaves_a_backtrace(self) -> None:
        install = self.work / "cuda"
        wrapper = install / "bin/compute-sanitizer"
        sanitizer = install / "compute-sanitizer/compute-sanitizer"
        wrapper.parent.mkdir(parents=True)
        sanitizer.parent.mkdir()
        shutil.move(self.scripted_sanitizer((CLEAN_MEMCHECK, 128 + signal.SIGSEGV), (CLEAN, 0)), sanitizer)
        # The bin/compute-sanitizer of a CUDA 13.4 install, word for word.
        wrapper.write_text('#!/bin/sh\n\nDIR="$(dirname -- "$(readlink -f -- "$0")")"\n'
                           'exec "$DIR"/../compute-sanitizer/compute-sanitizer "$@"\n')
        wrapper.chmod(0o755)
        configured = self.configure(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={wrapper}")
        self.assertEqual(configured.returncode, 0, configured.stderr)
        neighbour = install / "bin/neighbour"
        neighbour.write_text("#!/bin/sh\nkill -s SEGV $$\n")
        neighbour.chmod(0o755)
        core = self.plant("crash", wrapper)
        other = self.plant("other", neighbour)
        self.make_planted_cores()
        ran = self.run_registered("plain_memcheck")
        self.assertEqual(ran.returncode, 128 + signal.SIGSEGV, ran.stdout)
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE UNAVAILABLE: core {re.escape(str(other))} is of "
                                     rf"{re.escape(str(neighbour))}, not this run's$")
        self.assertTrue(other.exists(), "a core of another executable of the install stays in place")
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE: signal 11 \(SIGSEGV\), core {re.escape(str(core))} of "
                                     rf"{re.escape(str(install / 'bin/../compute-sanitizer/compute-sanitizer'))}, "
                                     r"cuda-gdb thread apply all bt$")
        self.assertFalse(core.exists())

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_backtrace_cuda_gdb_timed_out_on_is_marked_truncated(self) -> None:
        tools = self.work / "slow"
        tools.mkdir()
        (tools / "timeout").write_text('#!/bin/sh\nshift\n"$@"\nexit 124\n')
        (tools / "timeout").chmod(0o755)
        self.plant("crash", self.sanitizer)
        ran = self.crash(11, env=os.environ | {"TMPDIR": str(self.tmp), "PATH": f"{tools}:{os.environ['PATH']}"})
        self.assertRegex(ran.stdout, r"(?m)^SANITIZER BACKTRACE: signal 11 \(SIGSEGV\), core \S+ of /\S+, cuda-gdb thread apply all bt "
                                     r"\(truncated: cuda-gdb timed out\)$")

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_core_cuda_gdb_cannot_read_is_no_backtrace(self) -> None:
        core = self.plant("trunc", CORE_HEADER)
        ran = self.crash(11)
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE UNAVAILABLE: cuda-gdb could not read core {re.escape(str(core))}: \S")
        self.assertNotIn("SANITIZER BACKTRACE:", ran.stdout)
        self.assertTrue(core.exists(), "a core cuda-gdb cannot attribute stays in place")

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_core_of_the_target_leaves_a_backtrace(self) -> None:
        target = self.work / "run"
        target.write_text("#!/bin/sh\nkill -s SEGV $$\n")
        target.chmod(0o755)
        core = self.plant("crash", target)
        ran = self.crash(11)
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE: signal 11 \(SIGSEGV\), core {re.escape(str(core))} of "
                                     rf"{re.escape(str(target))}, cuda-gdb thread apply all bt$")
        self.assertFalse(core.exists())

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_backtrace_without_a_frame_is_no_backtrace(self) -> None:
        tools = self.work / "frameless"
        tools.mkdir()
        (tools / "cuda-gdb").write_text(textwrap.dedent(f"""\
            #!/bin/sh
            case "$*" in *'thread apply all bt'*) echo "No stack."; exit 1 ;; esac
            exec {shutil.which("cuda-gdb")} "$@"
            """))
        (tools / "cuda-gdb").chmod(0o755)
        core = self.plant("crash", self.sanitizer)
        ran = self.crash(11, env=os.environ | {"TMPDIR": str(self.tmp), "PATH": f"{tools}:{os.environ['PATH']}"})
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE UNAVAILABLE: cuda-gdb could not read core {re.escape(str(core))}: "
                                     r"No stack\.$")
        self.assertNotIn("SANITIZER BACKTRACE:", ran.stdout)
        self.assertFalse(core.exists(), "a core of the run is deleted")

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    @unittest.skipUnless(shutil.which("cuda-gdb"), "needs cuda-gdb")
    def test_a_core_of_another_executable_is_left_in_place(self) -> None:
        other = self.plant("other", foreign_core())
        ran = self.crash(11)
        self.assertEqual(ran.returncode, 11, ran.stdout)
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE UNAVAILABLE: core {re.escape(str(other))} is of /\S*/sh, "
                                     r"not this run's$")
        self.assertRegex(ran.stdout, r"(?m)^SANITIZER BACKTRACE UNAVAILABLE: signal 11 \(SIGSEGV\): no core of this run "
                                     r"appeared as \S+$")
        self.assertNotIn("SANITIZER BACKTRACE:", ran.stdout)
        self.assertTrue(other.exists())

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    def test_a_signalled_run_without_a_debugger_says_so_and_leaves_the_core(self) -> None:
        tools = self.work / "tools"
        tools.mkdir()
        for tool in ("cat", "cp", "grep", "sed", "tee", "mktemp", "rm", "head", "od", "tr", "wc", "sleep", "timeout"):
            (tools / tool).symlink_to(shutil.which(tool))
        core = self.plant("crash", self.sanitizer)
        ran = self.crash(11, env=os.environ | {"TMPDIR": str(self.tmp), "PATH": str(tools)})
        self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE UNAVAILABLE: no cuda-gdb on PATH to read core {re.escape(str(core))}$")
        self.assertTrue(core.exists(), "a core no cuda-gdb can attribute stays in place")

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    def test_a_signalled_run_with_core_dumps_disabled_says_so(self) -> None:
        ran = self.crash(11, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
        self.assertEqual(ran.returncode, 11, ran.stdout)
        self.assertRegex(ran.stdout, r"(?m)^SANITIZER BACKTRACE UNAVAILABLE: signal 11 \(SIGSEGV\): the core size limit is 0$")
        self.assertNotIn("SANITIZER BACKTRACE:", ran.stdout)

    def test_a_core_pattern_it_cannot_claim_from_touches_no_core(self) -> None:
        shared = self.work / "shared"
        (self.work / "link").symlink_to(shared, target_is_directory=True)
        (self.work / "nested").mkdir()  # "../shared" from there is `shared`
        apport = "|/usr/share/apport/apport -p%p -s%s -c%c -d%d -P%P -u%u -g%g -- %E"
        cases = (  # pattern (None: no such file), the unrelated core, the reason
            (None, self.work / "core.other.4242", r"cannot read a core_pattern from \S+"),
            ("", self.work / "core.other.4242", r"cannot read a core_pattern from \S+"),
            (apport, self.work / "core.other.4242", r"core_pattern pipes cores to /usr/share/apport/apport .*, "
                                                    r"outside this process's files"),
            (f"{shared}/core.%e.%p", shared / "core.other.4242",
             rf"core_pattern writes cores to the shared directory {re.escape(str(shared))}"),
            ("../shared/core.%e.%p", shared / "core.other.4242",
             r"core_pattern writes cores to the shared directory \.\./shared"),
            ("link/core.%p", shared / "core.4242", r"core_pattern writes cores to the shared directory link"),
        )
        for text, unrelated, reason in cases:
            with self.subTest(pattern=text):
                shutil.rmtree(shared, ignore_errors=True)
                (self.work / "core.other.4242").unlink(missing_ok=True)
                (self.work / "during.sh").unlink(missing_ok=True)
                pattern = self.work / "core_pattern"
                pattern.unlink(missing_ok=True)
                if text is not None:
                    pattern.write_text(text + "\n" if text else "")
                self.unrelated_core(unrelated)
                ran = self.crash(11, env=os.environ | {"TMPDIR": str(self.tmp),
                                                       "CUGEO_GEOMETRY_CUDA_SANITIZER_CORE_PATTERN_FILE": str(pattern)},
                                 cwd=self.work / "nested" if text and text.startswith("..") else self.work)
                self.assertEqual(ran.returncode, 11, ran.stdout)
                self.assertRegex(ran.stdout, rf"(?m)^SANITIZER BACKTRACE UNAVAILABLE: signal 11 \(SIGSEGV\): {reason}$")
                self.assertNotIn("SANITIZER BACKTRACE:", ran.stdout)
                self.assertNotIn("parameter not set", ran.stdout + ran.stderr)
                self.assertTrue(unrelated.exists(), ran.stdout)

    def test_a_signal_that_dumps_no_core_says_so(self) -> None:
        ran = self.crash("KILL")
        self.assertEqual(ran.returncode, 128 + signal.SIGKILL, ran.stdout)
        self.assertRegex(ran.stdout, r"(?m)^SANITIZER BACKTRACE UNAVAILABLE: signal 9 \(SIGKILL\) dumps no core$")

    @unittest.skipUnless(CLAIMED, CLAIMED_SKIP)
    def test_a_target_the_sanitizer_reports_signalled_without_its_signal_number_still_looks_for_a_core(self) -> None:
        ran = self.crash(255)
        self.assertEqual(ran.returncode, 255, ran.stdout)
        self.assertRegex(ran.stdout, r"(?m)^SANITIZER BACKTRACE UNAVAILABLE: a signal \(the sanitizer exited 255\): "
                                     r"no core of this run appeared as \S+$")

    def test_a_run_no_signal_ended_prints_no_backtrace_line(self) -> None:
        for output, status in ((TARGET_EXITED, 3), (HAZARD, 9), (CLEAN, 0)):
            with self.subTest(output=output, status=status):
                ran = self.attach_case((output, status), (CLEAN, 0), test="plain_memcheck")
                self.assertNotIn("SANITIZER BACKTRACE", ran.stdout)

    def test_a_failed_target_with_another_summary_gets_no_diagnosis(self) -> None:
        for output in (TARGET_SIGNALED + "========= ERROR SUMMARY: 1 error\n",
                       TARGET_EXITED + TARGET_EXITED.replace(": 0 errors", ": 2 errors")):
            with self.subTest(output=output):
                ran = self.attach_case((output, 11), (CLEAN, 0), test="plain_memcheck")
                self.assertEqual(ran.returncode, 11, ran.stdout)
                self.assertTrue(ran.stdout.startswith(output), ran.stdout)
                self.assertNotIn("SANITIZER TARGET FAILED", ran.stdout)

    def test_a_zero_status_without_one_clean_summary_fails(self) -> None:
        for output in (HAZARD, HAZARD_WARNING, UNSUMMARIZED, "", ATTACH_FAILURE, CLEAN + CLEAN, CLEAN_SUFFIXED,
                       CLEAN_AND_UNREAD_SUMMARY, CLEAN_AND_WARNING, CLEAN_AND_UNKNOWN_DIAGNOSTIC,
                       CLEAN_AND_SEPARATOR, HAZARD_COUNT_ONLY):
            with self.subTest(output=output):
                ran = self.attach_case((output, 0), (CLEAN, 0))
                self.assertEqual(ran.returncode, 76, ran.stdout)
                self.assertTrue(ran.stdout.startswith(output), ran.stdout)
                self.assertRegex(ran.stdout.splitlines()[-1], r"^SANITIZER RESULT UNRECOGNIZED: ")
                self.assertEqual(self.runs(), [RACECHECK_RUN])

    def test_an_attach_failure_is_repeated_once_and_the_repeat_decides(self) -> None:
        for first in (ATTACH_FAILURE, ATTACH_FAILURE_MEMCHECK):
            for repeat, status, expected in ((CLEAN, 0, 0), (HAZARD, 9, 9), (UNSUMMARIZED, 0, 76),
                                             (HAZARD_WARNING, 0, 76), (ATTACH_FAILURE, "TERM", 143)):
                with self.subTest(first=first, repeat=repeat, status=status):
                    ran = self.attach_case((first, 9), (repeat, status))
                    self.assertEqual(ran.returncode, expected, ran.stdout)
                    self.assertEqual(self.runs(), [RACECHECK_RUN] * 2)
                    retry = f"SANITIZER ATTACH RETRY: {self.work}/compute-sanitizer {RACECHECK_RUN}: "
                    self.assertTrue(ran.stdout.startswith(first + retry), ran.stdout)
                    self.assertIn(repeat, ran.stdout.split(retry, 1)[1])
                    self.assertNotIn("SANITIZER ATTACH FAILURE", ran.stdout)

    def requested_waits(self, delay: str | None) -> tuple[subprocess.CompletedProcess, list[str]]:
        """Run an attach failure then a clean repeat with CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY set to `delay` (unset
        for None), with `sleep` on PATH replaced by one that records its argument; returns the run and the
        recorded arguments."""
        self.scripted((ATTACH_FAILURE, 9), (CLEAN, 0))
        bin_dir, waits = self.work / "bin", self.work / "waits"
        bin_dir.mkdir(exist_ok=True)
        waits.unlink(missing_ok=True)
        (bin_dir / "sleep").write_text(f'#!/bin/sh\necho "$*" >> {waits}\n')
        (bin_dir / "sleep").chmod(0o755)
        environment = {"PATH": f"{bin_dir}:{os.environ['PATH']}"}
        with mock.patch.dict(os.environ, environment):
            os.environ.pop("CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY", None)
            if delay is not None:
                os.environ["CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY"] = delay
            ran = self.run_registered("nested_racecheck")
        return ran, waits.read_text().splitlines() if waits.exists() else []

    def test_the_repeat_waits_the_attach_delay(self) -> None:
        for delay, expected in (("0", "0"), ("2", "2"), (None, "10")):
            with self.subTest(delay=delay):
                ran, waits = self.requested_waits(delay)
                self.assertEqual(ran.returncode, 0, ran.stdout)
                self.assertEqual(waits, [expected])
                self.assertIn(f"running it once more in {expected} s\n", ran.stdout)
                self.assertEqual(self.runs(), [RACECHECK_RUN] * 2)

    def test_an_invalid_attach_delay_fails_before_anything_runs(self) -> None:
        for delay in ("", "-1", "1.5", "ten", "5s"):
            with self.subTest(delay=delay), mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY": delay}):
                ran = self.attach_case((CLEAN, 0))
                self.assertEqual(ran.returncode, 2, ran.stdout + ran.stderr)
                self.assertIn("SANITIZER ATTACH DELAY INVALID: ", ran.stderr)
                self.assertFalse((self.work / "runs").exists())

    def test_without_an_error_exitcode_an_attach_failure_is_the_one_that_exits_0(self) -> None:
        ran = self.attach_case((ATTACH_FAILURE_MEMCHECK, 0), (CLEAN_MEMCHECK, 0), test="plain_memcheck")
        self.assertEqual(ran.returncode, 0, ran.stdout)
        self.assertEqual(self.runs(), ["--tool memcheck run"] * 2)
        ran = self.attach_case((ATTACH_FAILURE_MEMCHECK, 9), (CLEAN_MEMCHECK, 0), test="plain_memcheck")
        self.assertEqual(ran.returncode, 9, ran.stdout)
        self.assertEqual(self.runs(), ["--tool memcheck run"])

    def test_two_attach_failures_fail_the_test_as_an_attach_failure(self) -> None:
        ran = self.attach_case((ATTACH_FAILURE, 9), (ATTACH_FAILURE, 9), (CLEAN, 0))
        self.assertEqual(ran.returncode, 75, ran.stdout)
        self.assertEqual(self.runs(), [RACECHECK_RUN] * 2)
        self.assertRegex(ran.stdout, rf"\nSANITIZER ATTACH FAILURE: \S*compute-sanitizer {RACECHECK_RUN}: could not "
                                     r"attach to the device")
        (self.work / "runs").unlink()
        results = dict(RESULT.findall(subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "-R",
                                                      "nested_racecheck"], capture_output=True, text=True).stdout))
        self.assertEqual(results, {"nested_racecheck": "Failed"})

    def test_a_run_whose_output_cannot_be_recorded_fails_with_70(self) -> None:
        self.scripted((CLEAN, 0), (CLEAN, 0))
        with open("/dev/full", "w") as full:
            ran = self.run_registered("nested_racecheck", stdout=full, stderr=subprocess.PIPE)
        self.assertEqual(ran.returncode, 70, ran.stderr)
        self.assertRegex(ran.stderr, r"(?m)^SANITIZER RUN UNRECORDED: tee exited 1; \S*compute-sanitizer exited 0$")
        self.scripted((CLEAN * 200, 0))
        def limit() -> None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        ran = subprocess.run(self.registered("nested_racecheck"), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True, env=os.environ | {"TMPDIR": str(self.tmp)}, preexec_fn=limit)
        self.assertEqual(ran.returncode, 70, ran.stderr)
        self.assertIn("SANITIZER RUN UNRECORDED: tee exited ", ran.stderr)

    def test_term_to_the_runner_alone_fails_it(self) -> None:
        self.scripted((CLEAN, "sleep"))
        runner = subprocess.Popen(self.registered("nested_racecheck"), stdout=subprocess.DEVNULL,
                                  env=os.environ | {"TMPDIR": str(self.tmp)})
        time.sleep(1)
        runner.send_signal(signal.SIGTERM)
        self.assertEqual(runner.wait(timeout=30), 128 + signal.SIGTERM)

    def test_no_recording_outlives_the_runner(self) -> None:
        self.scripted((CLEAN, 0))
        self.assertEqual(self.run_registered("nested_racecheck").returncode, 0)
        self.scripted((CLEAN, "sleep"))
        runner = subprocess.Popen(self.registered("nested_racecheck"), stdout=subprocess.DEVNULL,
                                  env=os.environ | {"TMPDIR": str(self.tmp)})
        time.sleep(1)
        runner.kill()
        runner.wait(timeout=30)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_a_sanitizer_whose_version_probe_fails_stops_the_configure(self) -> None:
        missing = 'printed no "Version <x.y[.z...]>" line'
        cases = {'echo "broken installation" >&2; exit 9': "`--version` failed (9)",
                 'echo "compute-sanitizer, unknown build"; exit 0': missing,
                 # A malformed version is no version: a prefix such as 2026.3 must not stand in for it.
                 'echo "Version 2026.3.bad"; exit 0': missing,
                 'echo "Version 2026.2.1garbage"; exit 0': missing,
                 'echo "Version 2026"; exit 0': missing,
                 'echo "Version "; exit 0': missing}
        for body, expected in cases.items():
            with self.subTest(body=body):
                sanitizer = self.fake_sanitizer(body)
                configured = self.configure(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
                self.assertNotEqual(configured.returncode, 0, configured.stdout)
                self.assertIn(f"CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}", configured.stderr)
                self.assertIn(expected, " ".join(configured.stderr.split()))


# A fixture with an external defect named by `waived_initcheck`.
WAIVER_PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    include("{module}")
    cugeo_geometry_cuda_sanitizer_external_defect(lib-read TOOL initcheck EXIT 9
      SIGNATURE {signatures})
    cugeo_geometry_cuda_sanitizer_command(_waived MIN_VERSION 2026.3 EXTERNAL_DEFECT lib-read TOOL initcheck)
    add_test(NAME waived_initcheck COMMAND ${{_waived}} --tool initcheck --error-exitcode 9
             --check-api-memory-access=yes run --flag)
    add_test(NAME plain_initcheck COMMAND ${{CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND}} --tool initcheck --error-exitcode 9 run)
    set_tests_properties(waived_initcheck plain_initcheck PROPERTIES LABELS "gpu;sanitizer")
    if(_waived_SKIPS)
      set_tests_properties(waived_initcheck PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    """)
INITCHECK_OPTIONS = "--tool initcheck --error-exitcode 9 --check-api-memory-access=yes"
REPRODUCED = """\
========= COMPUTE-SANITIZER
========= Uninitialized __global__ memory read of size 8 bytes
=========     at count_bits(const unsigned int *, int)+0x1c0
=========         by thread (3,0,0) in block (0,0,0)
=========\x20
probe: count 0
========= ERROR SUMMARY: 1 error
"""
CLEAN_INITCHECK = "========= COMPUTE-SANITIZER\nprobe: count 0\n========= ERROR SUMMARY: 0 errors\n"
# Reports of another read and a wrong count beside the defect report.
OTHER_READ = REPRODUCED.replace("count_bits", "other_kernel")
WRONG_COUNT = REPRODUCED.replace("probe: count 0", "probe: count 3")
SIGNATURES = ('"^========= Uninitialized __global__ memory read of size 8 bytes$" "^=========  +at count_bits" '
              '"^probe: count 0$" "^=========  +by thread"')
WAIVED_LINE = "SANITIZER EXTERNAL DEFECT WAIVED: lib-read: "
# Summaries that leave the defect's one report uncounted, miscounted or counted twice.
UNACCOUNTED_INITCHECK = {
    "summary removed": REPRODUCED.replace("========= ERROR SUMMARY: 1 error\n", ""),
    "summary repeated": REPRODUCED + "========= ERROR SUMMARY: 1 error\n",
    "another error counted": REPRODUCED.replace("1 error\n", "2 errors\n"),
    "another tool's summary": REPRODUCED.replace("ERROR SUMMARY: 1 error",
                                                 "RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)"),
}

# An entry naming the module's own racecheck-cub-warpspeed-scan declaration, and the report of
# sdk_geometry_functions_racecheck as compute-sanitizer 2026.4.0 prints it, its "and" lines cut to two.
WARPSPEED_PROJECT = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    include("{module}")
    cugeo_geometry_cuda_sanitizer_command(_waived MIN_VERSION 2026.3 EXTERNAL_DEFECT racecheck-cub-warpspeed-scan
      TOOL racecheck)
    add_test(NAME waived_racecheck COMMAND ${{_waived}} --tool racecheck --error-exitcode 9 run)
    """)
WARPSPEED_SUMMARY = "========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)\n"
WARPSPEED_REPORT = "\n".join((
    "========= COMPUTE-SANITIZER",
    '========= Error: Race reported between Write access at void cuda::ptx::__4::cp_async_bulk_ignore_oob<void>(cuda::std::__4::integral_constant<cuda::ptx::__4::dot_space, (cuda::ptx::__4::dot_space)2>, cuda::std::__4::integral_constant<cuda::ptx::__4::dot_space, (cuda::ptx::__4::dot_space)0>, void *, const void *, const unsigned int &, const unsigned int &, const unsigned int &, unsigned long *)+0x6960 in cp_async_bulk.h:138',
    '=========     and Write access at void cub::_V_300500_SM_1030::detail::warpspeed::squadStoreSmem<cugeo_geometry_cuda_cpp_gather_counts, cugeo_geometry_cuda_cpp_gather_counts, (int)9>(cub::_V_300500_SM_1030::detail::warpspeed::Squad, T1 *, const T2 (&)[T3])+0x5d40 in load_store.cuh:369 [256 hazards]',
    '=========     and Write access at void cub::_V_300500_SM_1030::detail::warpspeed::squadStoreSmem<cugeo_geometry_cuda_cpp_gather_counts, cugeo_geometry_cuda_cpp_gather_counts, (int)9>(cub::_V_300500_SM_1030::detail::warpspeed::Squad, T1 *, const T2 (&)[T3])+0x5d90 in load_store.cuh:369 [256 hazards]',
    "=========\x20",
    "geometry functions: ok",
)) + "\n" + WARPSPEED_SUMMARY
UNACCOUNTED_WARPSPEED = {
    "summary removed": WARPSPEED_REPORT.replace(WARPSPEED_SUMMARY, ""),
    "summary repeated": WARPSPEED_REPORT + WARPSPEED_SUMMARY,
    "a warning counted": WARPSPEED_REPORT.replace("1 hazard displayed (1 error, 0 warnings)",
                                                  "2 hazards displayed (1 error, 1 warning)"),
    "another error counted": WARPSPEED_REPORT.replace("1 hazard displayed (1 error, 0 warnings)",
                                                      "2 hazards displayed (2 errors, 0 warnings)"),
    "hazards not the sum": WARPSPEED_REPORT.replace("1 hazard displayed (1 error, 0 warnings)",
                                                    "1 hazard displayed (1 error, 1 warning)"),
    "another tool's summary": WARPSPEED_REPORT.replace(WARPSPEED_SUMMARY, "========= ERROR SUMMARY: 1 error\n"),
}


class ExternalDefectTests(unittest.TestCase):
    """An entry waives only its declared external defect."""

    scripted_sanitizer = ComputeSanitizerModuleTests.scripted_sanitizer
    registered = ComputeSanitizerModuleTests.registered
    run_registered = ComputeSanitizerModuleTests.run_registered
    runs = ComputeSanitizerModuleTests.runs

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.source = self.work / "source"
        self.source.mkdir()
        self.write_project(WAIVER_PROJECT)
        self.tmp = self.work / "tmp"
        self.tmp.mkdir()
        delay = mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY": "0"})
        delay.start()
        self.addCleanup(delay.stop)

    def write_project(self, text: str, signatures: str = SIGNATURES) -> None:
        (self.source / "CMakeLists.txt").write_text(text.format(module=MODULE, signatures=signatures))

    def configure(self, *options: str) -> subprocess.CompletedProcess:
        shutil.rmtree(self.work / "build", ignore_errors=True)
        return subprocess.run([CMAKE, "-S", str(self.source), "-B", str(self.work / "build"), *NO_SEARCH, *options],
                              capture_output=True, text=True)

    def scripted(self, *runs: tuple[str, int | str], version: str = "2026.3.0") -> None:
        """Configure the fixture with `scripted_sanitizer(*runs)`, which reports `version`."""
        (self.work / "runs").unlink(missing_ok=True)
        sanitizer = self.scripted_sanitizer(*runs)
        sanitizer.write_text(sanitizer.read_text().replace("Version 2026.3.0", f"Version {version}"))
        configured = self.configure(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
        self.assertEqual(configured.returncode, 0, configured.stderr)

    def case(self, *runs: tuple[str, int | str]) -> subprocess.CompletedProcess:
        self.scripted(*runs)
        return self.run_registered("waived_initcheck")

    def ctest_result(self) -> dict[str, str]:
        ran = subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "-R", "waived"], capture_output=True,
                             text=True, env=os.environ | {"TMPDIR": str(self.tmp)})
        return dict(RESULT.findall(ran.stdout))

    def test_matching_status_and_signatures_waive_the_entry(self) -> None:
        ran = self.case((REPRODUCED, 9))
        self.assertEqual(ran.returncode, 77, ran.stdout)
        self.assertIn(WAIVED_LINE, ran.stdout)
        self.assertEqual(self.runs(), [f"{INITCHECK_OPTIONS} run --flag"])
        self.scripted((REPRODUCED, 9))
        self.assertEqual(self.ctest_result(), {"waived_initcheck": "Skipped"})

    def test_any_declared_status_waives_and_no_other(self) -> None:
        self.write_project(WAIVER_PROJECT.replace(" EXIT 9", " EXIT 9 11", 1))
        for status, expected in ((9, 77), (11, 77), (7, 7), (1, 1)):
            with self.subTest(status=status):
                ran = self.case((REPRODUCED, status))
                self.assertEqual(ran.returncode, expected, ran.stdout)
                self.assertEqual(WAIVED_LINE in ran.stdout, expected == 77, ran.stdout)
        command = self.registered("waived_initcheck")
        self.assertEqual(command[2:8], ["--external-defect", "lib-read", "--exit-status", "9", "--exit-status", "11"])

    def test_wrong_status_or_missing_signature_fails(self) -> None:
        for output, status in ((REPRODUCED, 1), (OTHER_READ, 9), (WRONG_COUNT, 9), (REPRODUCED, 77)):
            with self.subTest(output=output, status=status):
                ran = self.case((output, status))
                self.assertNotIn(ran.returncode, (0, 77), ran.stdout)
                self.assertNotIn(WAIVED_LINE, ran.stdout)

    def test_an_extra_undeclared_diagnostic_is_not_waived(self) -> None:
        extra = REPRODUCED.replace(
            "========= ERROR SUMMARY: 1 error",
            "========= Invalid __global__ write of size 4 bytes\n"
            "=========     at cugeo_kernel\n========= ERROR SUMMARY: 2 errors",
        )
        ran = self.case((extra, 9))
        self.assertEqual(ran.returncode, 9, ran.stdout)
        self.assertNotIn(WAIVED_LINE, ran.stdout)

    def test_a_report_the_summary_does_not_count_exactly_is_not_waived(self) -> None:
        for case, output in UNACCOUNTED_INITCHECK.items():
            with self.subTest(case=case):
                ran = self.case((output, 9))
                self.assertEqual(ran.returncode, 9, ran.stdout)
                self.assertNotIn(WAIVED_LINE, ran.stdout)

    def test_the_warpspeed_scan_report_is_waived_only_with_its_one_summary(self) -> None:
        self.write_project(WARPSPEED_PROJECT)
        waived = "SANITIZER EXTERNAL DEFECT WAIVED: racecheck-cub-warpspeed-scan: "
        self.scripted((WARPSPEED_REPORT, 9))
        ran = self.run_registered("waived_racecheck")
        self.assertEqual(ran.returncode, 77, ran.stdout)
        self.assertIn(waived, ran.stdout)
        for case, output in UNACCOUNTED_WARPSPEED.items():
            with self.subTest(case=case):
                self.scripted((output, 9))
                ran = self.run_registered("waived_racecheck")
                self.assertEqual(ran.returncode, 9, ran.stdout)
                self.assertNotIn(waived, ran.stdout)

    def test_clean_entry_passes(self) -> None:
        ran = self.case((CLEAN_INITCHECK, 0))
        self.assertEqual(ran.returncode, 0, ran.stdout)
        self.assertNotIn(WAIVED_LINE, ran.stdout)
        self.scripted((CLEAN_INITCHECK, 0))
        self.assertEqual(self.ctest_result(), {"waived_initcheck": "Passed"})

    def test_attach_failure_retries_before_matching(self) -> None:
        ran = self.case((ATTACH_FAILURE_MEMCHECK, 9), (REPRODUCED, 9))
        self.assertEqual(ran.returncode, 77, ran.stdout)
        self.assertEqual(self.runs(), [f"{INITCHECK_OPTIONS} run --flag"] * 2)
        ran = self.case((ATTACH_FAILURE_MEMCHECK, 9), (ATTACH_FAILURE_MEMCHECK, 9))
        self.assertEqual(ran.returncode, 75, ran.stdout)

    def test_an_unwaived_entry_does_not_skip_on_77(self) -> None:
        self.scripted((REPRODUCED, 77))
        ran = self.run_registered("plain_initcheck")
        self.assertEqual((ran.returncode, self.runs()), (77, ["--tool initcheck --error-exitcode 9 run"]))
        listing = json.loads(subprocess.run([CTEST, "--test-dir", str(self.work / "build"), "--show-only=json-v1"],
                                            capture_output=True, text=True, check=True).stdout)
        skips = {test["name"]: {p["name"]: p["value"] for p in test.get("properties", [])}.get("SKIP_RETURN_CODE")
                 for test in listing["tests"]}
        self.assertEqual(skips, {"waived_initcheck": 77, "plain_initcheck": None})

    def test_the_command_carries_the_waiver_before_the_sanitizer(self) -> None:
        self.scripted((CLEAN_INITCHECK, 0))
        command = self.registered("waived_initcheck")
        self.assertEqual(command[2:16], [
            "--external-defect", "lib-read",
            "--exit-status", "9",
            "--signature", "^========= Uninitialized __global__ memory read of size 8 bytes$",
            "--signature", "^=========  +at count_bits", "--signature", "^probe: count 0$",
            "--signature", "^=========  +by thread",
            "--", str(self.work / "compute-sanitizer")])

    def test_without_a_new_enough_sanitizer_the_test_is_the_skip_stub(self) -> None:
        self.scripted((REPRODUCED, 9), version="2026.2.1")
        ran = self.run_registered("waived_initcheck")
        self.assertEqual(ran.returncode, 77)
        self.assertTrue(ran.stdout.startswith("SKIP "), ran.stdout)
        self.assertFalse((self.work / "runs").exists())

    def test_a_malformed_waiver_fails_before_anything_runs(self) -> None:
        self.scripted((REPRODUCED, 9))
        command = self.registered("waived_initcheck")
        end, status = command.index("--"), command.index("--exit-status")
        broken = {
            "no closing --": command[:end],
            "an unknown option": command[:4] + ["--bogus", "y"] + command[4:],
            "no status": command[:status] + command[status + 2:],
            "an empty status": command[:status + 1] + [""] + command[status + 2:],
            "a repeated status": command[:status] + command[status:status + 2] * 2 + command[status + 2:],
            "a zero exit status": [("0" if part == "9" and command[index - 1] == "--exit-status" else part)
                                   for index, part in enumerate(command)],
        }
        for case, argv in broken.items():
            with self.subTest(case=case):
                ran = subprocess.run(argv, capture_output=True, text=True, env=os.environ | {"TMPDIR": str(self.tmp)})
                self.assertEqual(ran.returncode, 2, ran.stdout + ran.stderr)
                self.assertIn("SANITIZER WAIVER INVALID: ", ran.stderr)
                self.assertFalse((self.work / "runs").exists())

    def test_a_defect_declared_or_named_wrongly_stops_the_configure(self) -> None:
        sanitizer = self.scripted_sanitizer((CLEAN_INITCHECK, 0))
        cases = {
            "an undeclared defect": ("EXTERNAL_DEFECT lib-read", "EXTERNAL_DEFECT lib-other", "is not declared"),
            "another tool": ("EXTERNAL_DEFECT lib-read TOOL initcheck", "EXTERNAL_DEFECT lib-read TOOL memcheck",
                             "is a initcheck defect"),
            "a second declaration": ("cugeo_geometry_cuda_sanitizer_command(_waived",
                                     "cugeo_geometry_cuda_sanitizer_external_defect(lib-read TOOL initcheck EXIT 9 SIGNATURE x)\ncugeo_geometry_cuda_sanitizer_command(_waived",
                                     "declared twice"),
            "no signature": ("SIGNATURE {signatures}", "", "needs SIGNATURE"),
            "no exit status": (" EXIT 9", "", "needs EXIT"),
            "a zero exit status": (" EXIT 9", " EXIT 0", "EXIT is a status from 1 to 255"),
            "a zero among the exit statuses": (" EXIT 9", " EXIT 9 0", "EXIT is a status from 1 to 255"),
            "a repeated exit status": (" EXIT 9", " EXIT 9 9", "EXIT lists 9 twice"),
            "an unknown tool": ("lib-read TOOL initcheck EXIT", "lib-read TOOL bogus EXIT", "TOOL is memcheck"),
        }
        for case, (old, new, expected) in cases.items():
            with self.subTest(case=case):
                self.assertIn(old, WAIVER_PROJECT)
                self.write_project(WAIVER_PROJECT.replace(old, new, 1))
                configured = self.configure(f"-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER={sanitizer}")
                self.assertNotEqual(configured.returncode, 0, configured.stdout)
                self.assertIn(expected, " ".join(configured.stderr.split()))


if __name__ == "__main__":
    unittest.main()
