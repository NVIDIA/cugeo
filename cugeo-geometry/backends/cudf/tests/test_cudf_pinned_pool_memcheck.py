#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of cudf_pinned_pool_memcheck.py against controlled sanitizer output.

A fake executable stands in for compute-sanitizer and runs through the real
run_compute_sanitizer.sh: it prints the next of the outputs in the JSON list
FAKE_OUTPUTS and exits FAKE_RC when set, else as compute-sanitizer does: the
--error-exitcode status when the output's ERROR SUMMARY counts an error, and
0 otherwise. The allowed leak record is the one compute-sanitizer 2026.3
printed for tests/cudf_pinned_pool_getter.cpp on libcudf 26.10. The configured
fixtures preserve the full native construction-failure reports for the approved
x86 and ARM libcudf/RMM pairs.
Identity tests use tiny library files and synthetic approved digest pairs at the
file-identity boundary; production images are not qualified by these tests.
These parser checks do not establish native sanitizer qualification.
"""

from __future__ import annotations

import json
import importlib.util
import hashlib
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from support.python_executable import write_python_executable

CHECK = Path(__file__).with_name("cudf_pinned_pool_memcheck.py")
IDENTITY_SCHEMA = hashlib.sha256(CHECK.parents[1].joinpath("cmake/build-identity.json.in").read_bytes()).hexdigest()
RUNNER = Path(__file__).parents[2] / "cuda" / "cmake" / "run_compute_sanitizer.sh"
FAKE = textwrap.dedent("""\
    import json, os, re, sys
    with open(os.environ["FAKE_RUNS"], "a+") as runs:
        runs.seek(0)
        run = len(runs.read().splitlines())
        runs.write(" ".join(sys.argv[1:]) + "\\n")
    output = json.loads(os.environ["FAKE_OUTPUTS"])[run]
    sys.stdout.write(output)
    if os.environ.get("FAKE_RC"):
        sys.exit(int(os.environ["FAKE_RC"]))
    errors = re.search(r"^========= ERROR SUMMARY: ([1-9][0-9]*) error", output, re.M)
    if errors and "--error-exitcode" in sys.argv:
        sys.exit(int(sys.argv[sys.argv.index("--error-exitcode") + 1]))
    if errors and "--error-exitcode=9" in sys.argv:
        sys.exit(9)
    sys.exit(0)
    """)

POOL_BYTES = 67_109_128
RMM = "rmm::_RMM_26_10::mr::"
STREAM = "cuda::__4::stream_ref"
UPSTREAM = "cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>"
POOL_FRAMES = (
    "cuMemHostAlloc [0x2ff7e3] in libcuda.so.1",
    " [0xa21ff] in librmm.so",
    " [0x70a47] in librmm.so",
    " [0xafd6f] in librmm.so",
    f"{RMM}pinned_host_memory_resource::allocate({STREAM}, unsigned long, unsigned long) [0x65e57] in librmm.so",
    f"{RMM}detail::pool_memory_resource_impl::block_from_upstream(unsigned long, {STREAM}) [0x5c017] in librmm.so",
    f"{RMM}detail::pool_memory_resource_impl::try_to_expand(unsigned long, unsigned long, {STREAM}) "
    "[0x5c187] in librmm.so",
    f"{RMM}detail::pool_memory_resource_impl::initialize_pool(unsigned long, std::optional<unsigned long>) "
    "[0x5c4fb] in librmm.so",
    f"{RMM}detail::pool_memory_resource_impl::pool_memory_resource_impl({UPSTREAM}, unsigned long, "
    "std::optional<unsigned long>) [0x5cdf7] in librmm.so",
    f"{RMM}pool_memory_resource::pool_memory_resource({UPSTREAM}, unsigned long, std::optional<unsigned long>) "
    "[0x657fb] in librmm.so",
    " [0x3b6734b] in libcudf.so",
    "cudf::get_pinned_memory_resource() [0x3b678bf] in libcudf.so",
    "main in cudf_pinned_pool_getter.cpp:6 [0xac3] in cugeo_geometry_cudf_libcudf_pinned_pool_getter",
)
SECOND_FRAMES = (
    "cuMemHostAlloc [0x2ff7e3] in libcuda.so.1",
    "cudaHostAlloc [0x5a1c0] in libcudart.so.13",
    "main in leak.cpp:9 [0xb10] in leak",
)
ATTACH_FAILURE = ("========= COMPUTE-SANITIZER\n"
                  "========= Error: Device not supported. Please refer to the \"Supported Devices\" section of the "
                  "sanitizer documentation\n"
                  "========= \n"
                  "========= ERROR SUMMARY: 1 error\n")


def leak(size: int, frames) -> str:
    lines = [f"Leaked {size:,} bytes at 0xf645ade00000",
             "    Saved host backtrace up to driver entry point at allocation time",
             *(f"        Host Frame: {frame}" for frame in frames), ""]
    return "".join(f"========= {line}\n" for line in lines)


def run_output(*records: str, errors: int | None = None, leaked=None, stdout: str = "case: PASS\n") -> str:
    sizes = leaked if leaked is not None else [int(r.split()[2].replace(",", "")) for r in records
                                               if r.startswith("========= Leaked ")]
    errors = len(records) if errors is None else errors
    noun = "error" if errors == 1 else "errors"
    allocations = len(sizes)
    return ("========= COMPUTE-SANITIZER\n" + stdout + "".join(records)
            + f"========= LEAK SUMMARY: {sum(sizes)} bytes leaked in {allocations} allocations\n"
            + f"========= ERROR SUMMARY: {errors} {noun}\n")


ALLOWED = leak(POOL_BYTES, POOL_FRAMES)
CONFIGURED = json.loads(CHECK.with_name("fixtures").joinpath("cudf_pinned_pool_configured_memcheck.json").read_text())
ARM_CAPTURE = json.loads(CHECK.with_name("fixtures").joinpath("cudf_pinned_pool_configured_arm_memcheck.json").read_text())
ARM_CONFIGURED = ARM_CAPTURE["report"]
CONFIGURED_FRAMES = tuple(line.split("Host Frame: ", 1)[1] for line in CONFIGURED.splitlines()
                          if "Host Frame: " in line)
CONFIGURED_OPTIONS = ("--configured-4096", "--")


class PinnedPoolMemcheckTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.images = {}
        self.components = []
        for name in ("libcudf", "rmm"):
            library = root / (name + ".so")
            library.write_bytes(("synthetic " + name).encode())
            digest = hashlib.sha256(library.read_bytes()).hexdigest()
            self.images[name] = digest
            self.components.append({"name": name, "version": "26.08.01", "properties": [
                {"key": "library.realpath", "value": str(library)},
                {"key": "library.sha256", "value": digest}]})
        self.arm_images = {}
        self.arm_components = []
        for name in ("libcudf", "rmm"):
            library = root / (name + "-arm.so")
            library.write_bytes(("synthetic ARM " + name).encode())
            digest = hashlib.sha256(library.read_bytes()).hexdigest()
            self.arm_images[name] = digest
            self.arm_components.append({"name": name, "version": "26.08.01", "properties": [
                {"key": "library.realpath", "value": str(library)},
                {"key": "library.sha256", "value": digest}]})
        self.identity = root / "cugeo-geometry-cudf-build-identity.json"
        self.identity.write_text(json.dumps({"schema": IDENTITY_SCHEMA, "package": "cugeo-geometry-cudf",
                                             "components": self.components}))
        self.fake = Path(self.directory.name) / "compute-sanitizer"
        write_python_executable(self.fake, FAKE, sys.executable)

    def check(self, *outputs: str, options=("--",), rc: int | None = None, exitcode=("--error-exitcode", "9")):
        runs = Path(self.directory.name) / "runs"
        self.runs = runs
        runs.unlink(missing_ok=True)
        env = dict(os.environ, FAKE_OUTPUTS=json.dumps(list(outputs)), FAKE_RUNS=str(runs),
                   CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY="0")
        env.pop("FAKE_RC", None)
        if rc is not None:
            env["FAKE_RC"] = str(rc)
        command = ["/bin/sh", str(RUNNER), str(self.fake), "--tool", "memcheck", "--leak-check", "full",
                   *exitcode, "binary"]
        options = list(options)
        if "--configured-4096" in options:
            options.insert(options.index("--configured-4096") + 1, str(self.identity))
        launcher = ("import importlib.util,json,sys; "
                    "spec=importlib.util.spec_from_file_location('check',sys.argv.pop(1)); "
                    "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                    "pairs=json.loads(sys.argv.pop(1)); "
                    "captured=tuple(json.loads(sys.argv.pop(1))); "
                    "other,=[prefix for pair,prefix in m.CONFIGURED_PROFILES.items() if pair!=captured]; "
                    "prefixes=(other,m.CONFIGURED_PROFILES[captured]); "
                    "m.CONFIGURED_PROFILES={tuple(p[n] for n in ('libcudf','rmm')):prefix "
                    "for p,prefix in zip(pairs,prefixes,strict=True)}; sys.exit(m.main())")
        return subprocess.run([sys.executable, "-c", launcher, str(CHECK), json.dumps([self.images, self.arm_images]),
                               json.dumps([ARM_CAPTURE["library_sha256"][n] for n in ("libcudf", "rmm")]),
                               *options, *command], env=env,
                              capture_output=True, text=True)

    def assertStatus(self, result, status: int):
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)

    def test_allowed_leak_alone_passes(self):
        result = self.check(run_output(ALLOWED))
        self.assertStatus(result, 0)
        self.assertIn(f"SANITIZER ALLOWED LEAK: {POOL_BYTES} bytes", result.stdout)
        self.assertIn("Leaked 67,109,128 bytes", result.stdout)

    def test_smaller_device_pool_passes(self):
        size = 40 * 1024 * 1024 + 256 + 264
        self.assertStatus(self.check(run_output(leak(size, POOL_FRAMES))), 0)

    def test_second_leak_fails(self):
        result = self.check(run_output(ALLOWED, leak(4096, SECOND_FRAMES)))
        self.assertStatus(result, 9)
        self.assertNotIn("SANITIZER ALLOWED LEAK", result.stdout)

    def test_second_leak_first_fails(self):
        self.assertStatus(self.check(run_output(leak(4096, SECOND_FRAMES), ALLOWED)), 9)

    def test_same_size_other_path_fails(self):
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, SECOND_FRAMES))), 9)

    def test_memcheck_error_beside_allowed_leak_fails(self):
        access = ("========= Invalid __global__ read of size 4 bytes\n"
                  "=========     at kernel()+0x40 in kernel.cu:3\n"
                  "========= \n")
        self.assertStatus(self.check(run_output(access, ALLOWED, errors=2, leaked=[POOL_BYTES])), 9)

    def test_size_outside_class_fails(self):
        for size in (POOL_BYTES + 256, 128 * 1024 * 1024 + 264, 264, 8, POOL_BYTES + 1,
                     40 * 1024 * 1024 + 264 + 1, 264 + 255):
            with self.subTest(size=size):
                self.assertStatus(self.check(run_output(leak(size, POOL_FRAMES))), 9)

    def test_pool_growth_fails(self):
        growth = (*POOL_FRAMES[:7], f"{RMM}detail::pool_memory_resource_impl::allocate(unsigned long, "
                  f"{STREAM}) [0x5d000] in librmm.so", *POOL_FRAMES[10:])
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, growth))), 9)

    def test_foreign_frame_inside_path_fails(self):
        frames = (*POOL_FRAMES[:10], "cugeo::geometry::cudf::make_pool() [0x1000] in libcugeo_geometry_cudf.so", *POOL_FRAMES[10:])
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 9)

    def test_other_getter_fails(self):
        frames = (*POOL_FRAMES[:11], "cudf::config_default_pinned_memory_resource(cudf::pinned_mr_options const&) "
                  "[0x3b67a00] in libcudf.so", POOL_FRAMES[12])
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 9)

    def test_mismatched_summaries_fail(self):
        for report, number, options in ((run_output(ALLOWED), "67,109,128", ("--",)),
                                        (CONFIGURED, "4360", CONFIGURED_OPTIONS)):
            for malformed in (",4360", "4,,360", "43,60", "436,0", "4360,", "0,004,360"):
                changed = report.replace("Leaked " + number + " bytes", "Leaked " + malformed + " bytes")
                self.assertStatus(self.check(changed, options=options), 9)

        self.assertStatus(self.check(run_output(ALLOWED, leaked=[POOL_BYTES, 64])), 9)
        self.assertStatus(self.check(run_output(ALLOWED, errors=2)), 9)

    def test_clean_run_passes(self):
        self.assertStatus(self.check(run_output()), 0)

    def test_expect_pool_leak(self):
        self.assertStatus(self.check(run_output(ALLOWED), options=["--expect-pool-leak", "--"]), 0)
        result = self.check(run_output(), options=["--expect-pool-leak", "--"])
        self.assertStatus(result, 1)
        self.assertIn("no longer leaks", result.stdout)
        self.assertStatus(self.check(run_output(ALLOWED, leak(4096, SECOND_FRAMES)),
                                     options=["--expect-pool-leak", "--"]), 9)

    def test_attach_retry_grades_last_run(self):
        result = self.check(ATTACH_FAILURE, run_output(ALLOWED))
        self.assertStatus(result, 0)
        self.assertIn("SANITIZER ATTACH RETRY:", result.stdout)

    def test_attach_failure_keeps_status(self):
        self.assertStatus(self.check(ATTACH_FAILURE, ATTACH_FAILURE), 75)

    def test_crash_keeps_status(self):
        self.assertStatus(self.check(run_output(ALLOWED), rc=139), 139)

    def test_unrecognized_clean_status_keeps_status(self):
        self.assertStatus(self.check(run_output(ALLOWED), rc=0), 76)

    def test_command_without_error_exitcode_is_refused(self):
        for exitcode in ((), ("--error-exitcode", "0"), ("--error-exitcode=0",)):
            with self.subTest(exitcode=exitcode):
                self.assertStatus(self.check(run_output(ALLOWED), exitcode=exitcode), 2)

    def test_error_exitcode_with_equals_sign(self):
        self.assertStatus(self.check(run_output(ALLOWED), exitcode=("--error-exitcode=9",)), 0)
        self.assertStatus(self.check(run_output(ALLOWED, leak(4096, SECOND_FRAMES)),
                                     exitcode=("--error-exitcode=9",)), 9)

    def test_command_without_separator_is_refused(self):
        self.assertStatus(self.check(run_output(ALLOWED), options=()), 2)
        self.assertStatus(self.check(run_output(ALLOWED), options=("--expect-pool-leak",)), 2)

    def test_other_nonzero_status_keeps_status(self):
        self.assertStatus(self.check(run_output(ALLOWED), rc=2), 2)

    def test_smallest_pool_passes(self):
        self.assertStatus(self.check(run_output(leak(256 + 264, POOL_FRAMES))), 0)

    def test_allocation_not_from_cumemhostalloc_fails(self):
        for frames in (("cudaHostAlloc [0x5a1c0] in libcudart.so.13", *POOL_FRAMES[1:]),
                       (" [0x1000] in librmm.so", *POOL_FRAMES), POOL_FRAMES[1:]):
            with self.subTest(first=frames[0]):
                self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 9)

    def test_incomplete_path_fails(self):
        for frames in (POOL_FRAMES[:4] + POOL_FRAMES[5:], POOL_FRAMES[:7] + POOL_FRAMES[8:],
                       POOL_FRAMES[:9] + POOL_FRAMES[10:], POOL_FRAMES[:10], POOL_FRAMES[:1], ()):
            with self.subTest(frames=len(frames)):
                self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 9)

    def test_option_before_error_exitcode(self):
        self.assertStatus(self.check(run_output(ALLOWED), exitcode=("--check-api-memory-access", "no",
                                                                    "--error-exitcode", "9")), 0)

    def test_separator_alone_is_refused(self):
        self.assertStatus(subprocess.run([sys.executable, str(CHECK), "--"], capture_output=True, text=True), 2)

    def test_foreign_frame_after_allocation_fails(self):
        frames = (POOL_FRAMES[0], "interposer_alloc [0x10] in libinterposer.so", *POOL_FRAMES[1:])
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 9)

    def test_missing_banner_fails(self):
        output = run_output(ALLOWED).replace("========= COMPUTE-SANITIZER\n", "")
        self.assertStatus(self.check(output), 9)
        for banner in ("========= A", "========= Z"):
            with self.subTest(banner=banner):
                output = run_output(ALLOWED).replace("========= COMPUTE-SANITIZER", banner)
                self.assertStatus(self.check(output), 9)

    def test_finding_without_leak_fails(self):
        access = ("========= Invalid __global__ read of size 4 bytes\n"
                  "=========     at kernel()+0x40 in kernel.cu:3\n"
                  "========= \n")
        self.assertStatus(self.check(run_output(access, errors=1, leaked=[])), 9)

    def test_diagnostic_before_leak_fails(self):
        self.assertStatus(self.check(run_output("========= Program hit an unexpected condition\n", ALLOWED,
                                                errors=1, leaked=[POOL_BYTES])), 9)

    def test_missing_backtrace_line_fails(self):
        record = ALLOWED.replace("=========     Saved host backtrace up to driver entry point at allocation time\n", "")
        self.assertStatus(self.check(run_output(record)), 9)

    def test_truncated_record_fails(self):
        output = "========= COMPUTE-SANITIZER\n" + ALLOWED.removesuffix("========= \n")
        self.assertStatus(self.check(output, rc=9), 9)
        self.assertStatus(self.check(output + "========= \n", rc=9), 9)

    def test_leaks_before_a_retry_line_fail(self):
        second = leak(4096, SECOND_FRAMES)
        for first in (run_output(second, ALLOWED), "========= COMPUTE-SANITIZER\n" + ALLOWED,
                      ATTACH_FAILURE.replace("========= \n", second), ATTACH_FAILURE + second):
            with self.subTest(first=first.splitlines()[1]):
                output = first + "SANITIZER ATTACH RETRY: binary: could not attach\n" + run_output(ALLOWED)
                self.assertStatus(self.check(output), 9)

    def test_attach_failure_shapes_before_a_retry_line(self):
        retry = "SANITIZER ATTACH RETRY: binary: could not attach\n"
        two = ATTACH_FAILURE.replace("========= \n", "========= \n" + ATTACH_FAILURE.splitlines()[1] + "\n"
                                     "========= \n").replace("1 error", "2 errors")
        self.assertStatus(self.check(two + retry + run_output(ALLOWED)), 0)
        self.assertStatus(self.check(ATTACH_FAILURE.replace("1 error", "2 errors") + retry + run_output(ALLOWED)),
                          9)
        self.assertStatus(self.check(ATTACH_FAILURE.removesuffix("========= ERROR SUMMARY: 1 error\n") + retry
                                     + run_output(ALLOWED)), 9)
        self.assertStatus(self.check(ATTACH_FAILURE.replace("========= COMPUTE-SANITIZER\n", "") + retry
                                     + run_output(ALLOWED)), 9)
        self.assertStatus(self.check(ATTACH_FAILURE + retry + ATTACH_FAILURE + retry + run_output(ALLOWED)), 9)
        self.assertStatus(self.check(run_output() + retry + run_output(ALLOWED)), 9)
        for banner in ("========= A", "========= Z"):
            with self.subTest(banner=banner):
                first = ATTACH_FAILURE.replace("========= COMPUTE-SANITIZER", banner)
                self.assertStatus(self.check(first + retry + run_output(ALLOWED)), 9)
        attach, separator = ATTACH_FAILURE.splitlines()[1:3]
        stray = "========= Program hit an unexpected condition"
        for first in ([stray, attach, separator], [attach, separator, stray]):
            with self.subTest(first=first):
                output = ("========= COMPUTE-SANITIZER\n" + "".join(f"{line}\n" for line in first)
                          + "========= ERROR SUMMARY: 1 error\n" + retry + run_output(ALLOWED))
                self.assertStatus(self.check(output), 9)

    def test_second_retry_line_fails(self):
        retry = "SANITIZER ATTACH RETRY: binary: could not attach\n"
        record = ALLOWED.splitlines(keepends=True)
        for final in (run_output(ALLOWED, stdout=f"case: PASS\n{retry}"),
                      run_output("".join(record[:3]) + retry + "".join(record[3:])),
                      run_output(ALLOWED).replace("========= ERROR SUMMARY", f"{retry}========= ERROR SUMMARY")):
            for outputs in ((ATTACH_FAILURE, final), (ATTACH_FAILURE + retry + final,)):
                with self.subTest(outputs=outputs):
                    self.assertStatus(self.check(*outputs), 9)
        self.assertStatus(self.check("".join(record[:3]) + retry + run_output(ALLOWED)), 9)

    def test_lines_end_only_at_newline(self):
        first = ATTACH_FAILURE.replace("========= COMPUTE-SANITIZER\n", "")
        for separator in ("\r", "\x0c", "\x85", " "):
            with self.subTest(separator=repr(separator)):
                output = run_output(first + f"case{separator}SANITIZER ATTACH RETRY: binary\n"
                                    "========= COMPUTE-SANITIZER\n" + ALLOWED, errors=1, leaked=[POOL_BYTES])
                self.assertStatus(self.check(output), 9)
                record = ALLOWED.removesuffix("\n").replace("\n", separator) + "\n"
                self.assertStatus(self.check(run_output(record, leaked=[POOL_BYTES])), 9)

    def test_runner_line_in_graded_output_fails(self):
        for line in ("SANITIZER RESULT UNRECOGNIZED: binary: exited 0", "SANITIZER ATTACH FAILURE: binary",
                     "SANITIZER RUN UNRECORDED: tee exited 1"):
            with self.subTest(line=line):
                self.assertStatus(self.check(run_output(ALLOWED, stdout=f"case: PASS\n{line}\n")), 9)

    def test_runner_status_as_error_exitcode_is_refused(self):
        for status in ("2", "70", "75", "76", "77", "130", "143"):
            with self.subTest(status=status):
                result = self.check(run_output(ALLOWED), rc=0, exitcode=("--error-exitcode", status))
                self.assertStatus(result, 2)
                self.assertIn("run_compute_sanitizer.sh exits with itself", result.stderr)
        self.assertStatus(self.check(run_output(ALLOWED), rc=0, exitcode=("--error-exitcode=76",)), 2)

    def test_static_runtime_allocation_passes(self):
        frames = ("cudaHostAlloc [0x7e1c0] in librmm.so", *POOL_FRAMES[1:10],
                  "cudf::make_default_pinned_mr(std::optional<unsigned long>) [0x3b6734b] in libcudf.so",
                  *POOL_FRAMES[11:])
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 0)
        self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames), leak(4096, SECOND_FRAMES))), 9)

    def test_allocation_frame_library_is_checked(self):
        for first in ("cudaHostAlloc [0x5a1c0] in libcudart.so.13", "cudaHostAlloc [0x7e1c0] in libcudf.so",
                      "cuMemHostAlloc [0x2ff7e3] in librmm.so", "cuMemHostAlloc [0x2ff7e3] in libother.so"):
            with self.subTest(first=first):
                self.assertStatus(self.check(run_output(leak(POOL_BYTES, (first, *POOL_FRAMES[1:])))), 9)

    def test_getter_frame_library_is_checked(self):
        for library in ("libother.so", "librmm.so"):
            with self.subTest(library=library):
                getter = POOL_FRAMES[11].replace("libcudf.so", library)
                self.assertStatus(self.check(run_output(leak(POOL_BYTES, (*POOL_FRAMES[:11], getter,
                                                                          POOL_FRAMES[12])))), 9)

    def test_pool_frame_library_is_checked(self):
        for index in (4, 7, 9):
            with self.subTest(frame=index):
                frame = POOL_FRAMES[index].replace("librmm.so", "libother.so")
                frames = (*POOL_FRAMES[:index], frame, *POOL_FRAMES[index + 1:])
                self.assertStatus(self.check(run_output(leak(POOL_BYTES, frames))), 9)


    def test_configured_report_requires_opt_in(self):
        self.assertStatus(self.check(CONFIGURED), 9)
        result = self.check(CONFIGURED, options=CONFIGURED_OPTIONS)
        self.assertStatus(result, 0)
        self.assertIn("SANITIZER ALLOWED LEAK: 4360 bytes", result.stdout)
        self.assertIn(CONFIGURED, result.stdout)
        self.assertStatus(self.check(run_output(ALLOWED), options=CONFIGURED_OPTIONS), 9)
        getter = run_output(leak(4360, POOL_FRAMES))
        self.assertStatus(self.check(getter), 0)
        self.assertStatus(self.check(getter, options=CONFIGURED_OPTIONS), 9)
        original = self.identity.read_bytes()
        for name in ("libcudf", "rmm"):
            library = Path(next(c for c in self.components if c["name"] == name)["properties"][0]["value"])
            content = library.read_bytes()
            library.write_bytes(content + b" different image, same version/profile")
            self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
            library.write_bytes(content)
        for document in ({}, {"schema": IDENTITY_SCHEMA, "package": "cugeo-geometry-cudf", "components": []},
                         {"schema": IDENTITY_SCHEMA, "package": "cugeo-geometry-cudf", "components": self.components * 2}):
            self.identity.write_text(json.dumps(document))
            self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
        self.identity.unlink()
        self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
        self.identity.write_bytes(original)

    def test_valid_other_image_runs_strictly(self):
        original = self.identity.read_bytes()
        options = ("--configured-4096", "--expect-pool-leak", "--")
        for name in ("libcudf", "rmm"):
            document = json.loads(original)
            component = next(c for c in document["components"] if c["name"] == name)
            library = Path(component["properties"][0]["value"])
            content = library.read_bytes()
            try:
                library.write_bytes(content + b" valid different image, unchanged version")
                component["properties"][1]["value"] = hashlib.sha256(library.read_bytes()).hexdigest()
                self.identity.write_text(json.dumps(document))
                scenarios = [(run_output(), None, 0), (CONFIGURED, None, 9),
                             (run_output(leak(4360, CONFIGURED_FRAMES), leak(4096, SECOND_FRAMES)), None, 9),
                             ("unknown output\n", 0, 76)]
                scenarios.extend((CONFIGURED, status, status) for status in (1, 2, 70, 75, 76, 77, 130, 143))
                for output, status, expected in scenarios:
                    with self.subTest(image=name, status=status, output=output):
                        result = self.check(output, options=options, rc=status)
                        self.assertStatus(result, expected)
                        self.assertEqual(len(self.runs.read_text().splitlines()), 1)
                        self.assertIn(output, result.stdout)
                        self.assertNotIn("SANITIZER ALLOWED LEAK", result.stdout)
                        self.assertNotIn("remove the libcudf", result.stdout)
            finally:
                library.write_bytes(content)
                self.identity.write_bytes(original)

    def test_invalid_identity_never_runs_command(self):
        original = self.identity.read_bytes()
        invalid = ["not json", "null", "[]"]
        for key, value in (("schema", True), ("schema", 1), ("schema", 2),
                           ("schema", "0" * 64), ("schema", None), ("package", "other"),
                           ("components", [])):
            document = json.loads(original)
            document[key] = value
            invalid.append(json.dumps(document))
        for name in ("libcudf", "rmm"):
            for change in ("duplicate-component", "missing-component", "duplicate-path", "duplicate-hash",
                           "missing-path", "missing-hash", "relative-path", "unavailable-path", "hash-lie",
                           "unreadable-path", "malformed-hash"):
                document = json.loads(original)
                component = next(c for c in document["components"] if c["name"] == name)
                properties = component["properties"]
                if change == "duplicate-component":
                    document["components"].append(component)
                elif change == "missing-component":
                    document["components"].remove(component)
                elif change.startswith("duplicate-"):
                    properties.append(dict(properties[0 if change.endswith("path") else 1]))
                elif change.startswith("missing-"):
                    properties.pop(0 if change.endswith("path") else 1)
                elif change == "relative-path":
                    properties[0]["value"] = "relative.so"
                elif change == "unavailable-path":
                    properties[0]["value"] = str(Path(self.directory.name) / "absent.so")
                elif change == "unreadable-path":
                    properties[0]["value"] = self.directory.name
                else:
                    properties[1]["value"] = "0" * 64 if change == "hash-lie" else "not-a-digest"
                invalid.append(json.dumps(document))
        try:
            for document in invalid:
                with self.subTest(identity=document):
                    self.identity.write_text(document)
                    self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
                    self.assertFalse(self.runs.exists())
            self.identity.unlink()
            self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
            self.assertFalse(self.runs.exists())
            self.identity.write_bytes(original)
            for component in self.components:
                library = Path(component["properties"][0]["value"])
                content = library.read_bytes()
                try:
                    library.write_bytes(content + b" unrecorded drift")
                    self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
                    self.assertFalse(self.runs.exists())
                finally:
                    library.write_bytes(content)
            document = json.loads(original)
            first, second = (Path(c["properties"][0]["value"]) for c in self.components)
            first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
            try:
                first.write_bytes(first_bytes + b" valid other image")
                document["components"][0]["properties"][1]["value"] = hashlib.sha256(first.read_bytes()).hexdigest()
                second.write_bytes(second_bytes + b" unrecorded drift")
                self.identity.write_text(json.dumps(document))
                self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS), 2)
                self.assertFalse(self.runs.exists())
            finally:
                first.write_bytes(first_bytes)
                second.write_bytes(second_bytes)
        finally:
            self.identity.write_bytes(original)

    def test_captured_arm_pair_selects_captured_prefix(self):
        spec = importlib.util.spec_from_file_location("captured_matcher", CHECK)
        matcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(matcher)
        pair = tuple(ARM_CAPTURE["library_sha256"][name] for name in ("libcudf", "rmm"))
        frames = tuple(tuple(line.split("Host Frame: ", 1)[1].rsplit(" in ", 1))
                       for line in ARM_CONFIGURED.splitlines() if "Host Frame: " in line)
        self.assertEqual(matcher.CONFIGURED_PROFILES.get(pair), frames[:9])

    def test_configured_profiles_follow_image_pairs(self):
        original = self.identity.read_bytes()
        options = ("--configured-4096", "--expect-pool-leak", "--")
        try:
            for components, report, crossed in ((self.components, CONFIGURED, ARM_CONFIGURED),
                                                (self.arm_components, ARM_CONFIGURED, CONFIGURED)):
                self.identity.write_text(json.dumps({"schema": IDENTITY_SCHEMA, "package": "cugeo-geometry-cudf",
                                                     "components": components}))
                result = self.check(report, options=options)
                self.assertStatus(result, 0)
                self.assertIn(report, result.stdout)
                self.assertIn("SANITIZER ALLOWED LEAK: 4360 bytes", result.stdout)
                self.assertStatus(self.check(crossed, options=options), 9)
                self.assertStatus(self.check(run_output(leak(4360, POOL_FRAMES)), options=options), 9)
                self.assertStatus(self.check(run_output(), options=options), 1)
            for components in ([self.components[0], self.arm_components[1]],
                               [self.arm_components[0], self.components[1]]):
                self.identity.write_text(json.dumps({"schema": IDENTITY_SCHEMA, "package": "cugeo-geometry-cudf",
                                                     "components": components}))
                for report in (CONFIGURED, ARM_CONFIGURED):
                    result = self.check(report, options=options)
                    self.assertStatus(result, 9)
                    self.assertNotIn("SANITIZER ALLOWED LEAK", result.stdout)
                self.assertStatus(self.check(run_output(), options=options), 0)
        finally:
            self.identity.write_bytes(original)

    def test_arm_configured_report_keeps_strict_guards(self):
        original = self.identity.read_bytes()
        self.identity.write_text(json.dumps({"schema": IDENTITY_SCHEMA, "package": "cugeo-geometry-cudf",
                                             "components": self.arm_components}))
        frames = tuple(line.split("Host Frame: ", 1)[1] for line in ARM_CONFIGURED.splitlines()
                       if "Host Frame: " in line)
        try:
            for index in range(9):
                changed = (*frames[:index], frames[index].replace("[0x", "[0x1"), *frames[index + 1:])
                self.assertStatus(self.check(run_output(leak(4360, changed)), options=CONFIGURED_OPTIONS), 9)
            for output in (run_output(leak(4359, frames)), run_output(leak(4361, frames)),
                           run_output(leak(4360, frames), leak(4096, SECOND_FRAMES)),
                           run_output(leak(4360, frames), errors=2),
                           ARM_CONFIGURED + "========= Unknown diagnostic\n",
                           ARM_CONFIGURED.replace("Leaked 4360 bytes", "Leaked 4,,360 bytes")):
                self.assertStatus(self.check(output, options=CONFIGURED_OPTIONS), 9)
            self.assertStatus(self.check(ATTACH_FAILURE, ARM_CONFIGURED, options=CONFIGURED_OPTIONS), 0)
            retry = "SANITIZER ATTACH RETRY: binary: could not attach\n"
            self.assertStatus(self.check(ARM_CONFIGURED + retry + ARM_CONFIGURED,
                                         options=CONFIGURED_OPTIONS), 9)
            self.assertStatus(self.check(ARM_CONFIGURED, options=CONFIGURED_OPTIONS, rc=139), 139)
            self.assertStatus(self.check(ARM_CONFIGURED, options=CONFIGURED_OPTIONS, rc=0), 76)
            library = Path(self.arm_components[1]["properties"][0]["value"])
            content = library.read_bytes()
            try:
                library.write_bytes(content + b" unrecorded drift")
                self.assertStatus(self.check(ARM_CONFIGURED, options=CONFIGURED_OPTIONS), 2)
                self.assertFalse(self.runs.exists())
            finally:
                library.write_bytes(content)
            self.assertStatus(self.check(ARM_CONFIGURED, options=CONFIGURED_OPTIONS), 0)
        finally:
            self.identity.write_bytes(original)

    def test_configured_size_is_exact(self):
        for size in (264, 520, 4096, 4359, 4361, 4616, POOL_BYTES):
            with self.subTest(size=size):
                self.assertStatus(self.check(run_output(leak(size, CONFIGURED_FRAMES)),
                                             options=CONFIGURED_OPTIONS), 9)

    def test_configured_complete_path_is_required(self):
        for index, frame in enumerate(CONFIGURED_FRAMES[:9]):
            for frames in (CONFIGURED_FRAMES[:index] + CONFIGURED_FRAMES[index + 1:],
                           (*CONFIGURED_FRAMES[:index], frame.replace("[0x", "[0x1"),
                            *CONFIGURED_FRAMES[index + 1:]),
                           (*CONFIGURED_FRAMES[:index], frame.rsplit(" in ", 1)[0] + " in libother.so",
                            *CONFIGURED_FRAMES[index + 1:]),
                           (*CONFIGURED_FRAMES[:index], "foreign() [0x1] in libcudf.so",
                            *CONFIGURED_FRAMES[index:])):
                with self.subTest(frame=index, frames=frames):
                    self.assertStatus(self.check(run_output(leak(4360, frames)),
                                                 options=CONFIGURED_OPTIONS), 9)
        self.assertStatus(self.check(run_output(leak(4360, CONFIGURED_FRAMES[:8])),
                                     options=CONFIGURED_OPTIONS), 9)

    def test_configured_additional_findings_fail(self):
        configured = leak(4360, CONFIGURED_FRAMES)
        access = "========= Invalid __global__ read of size 4 bytes\n========= \n"
        for output in (run_output(configured, leak(4096, SECOND_FRAMES)),
                       run_output(leak(4096, SECOND_FRAMES), configured),
                       run_output(configured, configured),
                       run_output(access, configured, errors=2, leaked=[4360]),
                       run_output(configured, errors=2),
                       run_output(configured, leaked=[4360, 64])):
            with self.subTest(output=output):
                self.assertStatus(self.check(output, options=CONFIGURED_OPTIONS), 9)

    def test_configured_malformed_reports_fail(self):
        for output in (CONFIGURED.replace("========= COMPUTE-SANITIZER\n", ""),
                       CONFIGURED.replace("========= COMPUTE-SANITIZER", "========= Z"),
                       CONFIGURED.replace("=========     Saved host backtrace up to driver entry point "
                                          "at allocation time\n", ""),
                       CONFIGURED.replace("========= ERROR SUMMARY: 1 error\n", ""),
                       CONFIGURED.replace("========= LEAK SUMMARY: 4360 bytes leaked in 1 allocations\n", ""),
                       CONFIGURED + "========= Unknown diagnostic\n",
                       CONFIGURED + "SANITIZER RESULT UNRECOGNIZED: binary\n",
                       CONFIGURED.replace("========= Leaked", "========= Unknown\n========= Leaked"),
                       CONFIGURED.replace("\n", "\r\n")):
            with self.subTest(output=output):
                self.assertStatus(self.check(output, options=CONFIGURED_OPTIONS, rc=9), 9)

    def test_configured_retry_keeps_first_attempt_checks(self):
        retry = "SANITIZER ATTACH RETRY: binary: could not attach\n"
        self.assertStatus(self.check(ATTACH_FAILURE, CONFIGURED, options=CONFIGURED_OPTIONS), 0)
        for first in (CONFIGURED, CONFIGURED.rsplit("========= LEAK SUMMARY:", 1)[0],
                      ATTACH_FAILURE.replace("========= COMPUTE-SANITIZER\n", ""),
                      ATTACH_FAILURE.replace("1 error", "2 errors"),
                      ATTACH_FAILURE + retry + ATTACH_FAILURE):
            with self.subTest(first=first):
                self.assertStatus(self.check(first + retry + CONFIGURED, options=CONFIGURED_OPTIONS), 9)
        self.assertStatus(self.check(ATTACH_FAILURE + retry + CONFIGURED + retry + CONFIGURED,
                                     options=CONFIGURED_OPTIONS), 9)

    def test_configured_exit_disagreement_fails(self):
        missing_summary = CONFIGURED.replace("========= ERROR SUMMARY: 1 error\n", "")
        self.assertStatus(self.check(missing_summary, options=CONFIGURED_OPTIONS), 76)
        for status in (0, 2, 139):
            with self.subTest(status=status):
                self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS, rc=status),
                                  76 if status == 0 else status)
        self.assertStatus(self.check(CONFIGURED, options=CONFIGURED_OPTIONS,
                                     exitcode=("--error-exitcode", "76")), 2)

    def test_configured_removal_signal(self):
        options = ("--configured-4096", "--expect-pool-leak", "--")
        self.assertStatus(self.check(CONFIGURED, options=options), 0)
        result = self.check(run_output(), options=options)
        self.assertStatus(result, 1)
        self.assertIn("no longer leaks", result.stdout)


class PythonExecutableTest(unittest.TestCase):
    def test_shell_launcher_preserves_python_process_contract(self):
        body = textwrap.dedent("""\
            import json, os, sys
            print(json.dumps({"executable": sys.executable, "args": sys.argv[1:],
                              "token": os.environ["FIXTURE_TOKEN"], "path": os.environ["PATH"]}))
            print("fixture-stderr", file=sys.stderr)
            sys.exit(int(sys.argv[1]))
            """)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            short = root / "python's short"
            parent = root / ("a" * 80) / ("b" * 80)
            parent.mkdir(parents=True)
            long_name = "python's " + "x" * max(1, 260 - len(str(parent)) - 1 - len("python's "))
            long = parent / long_name
            self.assertGreaterEqual(len(str(long)), 260)
            for interpreter in (short, long):
                interpreter.symlink_to(Path(sys.executable).resolve())
                tool = root / "python's fixture"
                write_python_executable(tool, body, str(interpreter))
                env = dict(os.environ, FIXTURE_TOKEN="inherited value")
                for status in (0, 17):
                    with self.subTest(interpreter=interpreter, status=status):
                        args = [str(status), "space separated", "single'quote", 'double"quote']
                        run = subprocess.run([str(tool), *args], env=env, capture_output=True, text=True)
                        self.assertEqual(run.returncode, status, run.stderr)
                        self.assertEqual(json.loads(run.stdout), {
                            "executable": str(interpreter), "args": args,
                            "token": "inherited value", "path": env["PATH"],
                        })
                        self.assertEqual(run.stderr, "fixture-stderr\n")


if __name__ == "__main__":
    unittest.main()
