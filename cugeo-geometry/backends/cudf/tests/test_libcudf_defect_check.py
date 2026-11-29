#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of libcudf_defect_check.py against controlled sanitizer and binary output.

A fake executable stands in for both compute-sanitizer and the reproducer
binary, and the sanitizer runs through the real run_compute_sanitizer.sh: the
fake prints FAKE_VERSION for --version, and otherwise the next of the outputs
in the JSON list FAKE_OUTPUTS, exiting FAKE_RC when set, else as
compute-sanitizer does: the --error-exitcode status when the output's ERROR
SUMMARY counts an error, and 0 otherwise. Each test asserts the checker's
exit status (0 observation equals the expectation, 1 differs, 2 no
observation, 77 skipped).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock
from pathlib import Path

from support.python_executable import write_python_executable

CHECK = Path(__file__).with_name("libcudf_defect_check.py")
RUNNER = Path(__file__).parents[2] / "cuda" / "cmake" / "run_compute_sanitizer.sh"
# initcheck output of `cugeo_geometry_cudf_libcudf_defect_reproducers parquet-read` on
# stock libcudf: 2026.3 on an RTX 6000 Ada, and, in the -gb300 file, on a GB300
# 1g MIG slice (sm_103), which reports every page offset the page-header
# decoder's scan writes as uninitialized and none of the scan's own reads.
# The -gb10 files hold parquet-read and copy-bitmask on a GB10 (sm_121, an
# integrated device) with the RAPIDS 26.10 wheels, whose libcudf strips the
# internal frames of both defect sites, and with
# LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION=OFF as the check runs them.
CAPTURED = Path(__file__).parent / "fixtures" / "libcudf_defect"
FAKE = textwrap.dedent("""\
    import json, os, re, sys
    if "--version" in sys.argv:
        version = os.environ["FAKE_VERSION"]
        if version:
            print("NVIDIA (R) Compute Sanitizer")
            print(f"Version {version} (build 1) (public-release)")
        sys.exit(0)
    with open(os.environ["FAKE_RUNS"], "a+") as runs:
        runs.seek(0)
        run = len(runs.read().splitlines())
        runs.write(" ".join(sys.argv[1:]) + "\\n")
    with open(os.environ["FAKE_RUNS"] + ".memory", "a") as memory:
        memory.write(os.environ.get("LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION", "unset") + "\\n")
    output = json.loads(os.environ["FAKE_OUTPUTS"])[run]
    sys.stdout.write(output)
    if os.environ.get("FAKE_RC"):
        sys.exit(int(os.environ["FAKE_RC"]))
    errors = re.search(r"^========= ERROR SUMMARY: ([1-9][0-9]*) error", output, re.M)
    if errors and "--error-exitcode" in sys.argv:
        sys.exit(int(sys.argv[sys.argv.index("--error-exitcode") + 1]))
    sys.exit(0)
    """)


def report(kind: str, *frames: str) -> str:
    header = {
        "kernel": "Uninitialized __global__ memory read of size 4 bytes",
        "host": "Host API memory access error at host access to 0x7f0000000200 of size 64 bytes",
    }.get(kind, kind)
    lines = [f"========= {header}", "=========     Saved host backtrace up to driver entry point at error"]
    lines += [f"=========         Host Frame: {frame} [0x10] in libcudf.so" for frame in frames]
    return "\n".join(lines) + "\n========= \n"


def initcheck(*reports: str, case: str, errors: int | None = None, summary: bool = True) -> str:
    count = len(reports) if errors is None else errors
    tail = f"========= ERROR SUMMARY: {count} error{'' if count == 1 else 's'}\n" if summary else ""
    return "========= COMPUTE-SANITIZER\n" + "".join(reports) + f"{case}: PASS\n" + tail


COPY = report("host", "cudf::detail::copy_bitmask(unsigned int const*, int, int)")
PAYLOAD = report("host", "cudf::to_arrow_host(cudf::column_view const&)")
CONCATENATE = report("kernel", "void cudf::detail::(anonymous namespace)::fused_concatenate_kernel<int, 256, true>()",
                     "cudf::concatenate(std::span<cudf::column_view const>)")
SCAN = report("kernel", "void cudf::io::parquet::detail::decode_page_headers_impl<0>()")
DESCRIPTOR = report("host", "cudf::io::parquet::detail::reader_impl::setup_next_subpass(int)")
UNTRACKED = report("kernel", "void cub::detail::transform::transform_kernel<cudf::io::parquet::detail::"
                   "get_page_span_by_column>()",
                   "cudf::io::parquet::detail::reader_impl::setup_next_subpass(int)")
# initcheck 2026.3 output on a device it failed to attach to.
ATTACH_FAILURE = ("========= COMPUTE-SANITIZER\n"
                  "========= Error: Device not supported. Please refer to the \"Supported Devices\" section of the "
                  "sanitizer documentation\n========= \n========= ERROR SUMMARY: 1 error\n")


SPLIT_METADATA = report("host", "cudf::detail::cuda_memcpy_async_impl()",
                        "cudf::(anonymous namespace)::compute_splits()").replace("size 64 bytes", "size 83968 bytes")
SPLIT_DESTINATIONS = report("host", "cudf::detail::cuda_memcpy_async_impl()",
                            "cudf::detail::contiguous_split()").replace("size 64 bytes", "size 81920 bytes")
SPLIT_PACKED = report("host", "cudaMemcpyAsync", "(anonymous namespace)::contiguousSplitPackedCopy()")


# Provider-only split-sizing report: the source-sizing capture, destination
# return type and diagnostic executable distinguish it from consumer reads.
SPLIT_SIZING = """\
========= Uninitialized __global__ memory read of size 4 bytes
=========     at void cub::detail::transform::transform_kernel<cub::detail::transform::policy_selector_from_types<(bool)1, (bool)1, cuda::std::__4::tuple<cuda::__4::counting_iterator<unsigned long, __int128>>, cudf::<unnamed>::dst_buf_info *>, int, cuda::__4::always_true, cuda::__4::__detail::__return_type_wrapper<cudf::<unnamed>::dst_buf_info, cudf::<unnamed>::compute_splits(const cudf::table_view &, const std::vector<int, std::allocator<int>> &, unsigned long, int, unsigned long, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>)::[lambda(unsigned long) (instance 1)]>, cudf::<unnamed>::dst_buf_info *, cuda::__4::counting_iterator<unsigned long, __int128>>(T2, int, bool, T3, T4, T5, cub::detail::transform::kernel_arg<T6>...)+0x430
=========     by thread (99,0,0) in block (0,0,0)
=========     Address 0x12a9215968
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: cudaLaunchKernel [0x3dc8b13] in libcudf.so
=========         Host Frame: void cub::detail::transform::transform_kernel<cub::detail::transform::policy_selector_from_types<true, true, cuda::std::__4::tuple<cuda::__4::counting_iterator<unsigned long, __int128> >, cudf::(anonymous namespace)::dst_buf_info*>, int, cuda::__4::always_true, cuda::__4::__detail::__return_type_wrapper<cudf::(anonymous namespace)::dst_buf_info, __nv_dl_wrapper_t<__nv_dl_tag<std::unique_ptr<cudf::(anonymous namespace)::packed_partition_buf_size_and_dst_buf_info, std::default_delete<cudf::(anonymous namespace)::packed_partition_buf_size_and_dst_buf_info> > (*)(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, unsigned long, int, unsigned long, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>), &cudf::(anonymous namespace)::compute_splits, 1u>, cudf::(anonymous namespace)::src_buf_info* const, int const, int* const, long* const, int> >, cudf::(anonymous namespace)::dst_buf_info*, cuda::__4::counting_iterator<unsigned long, __int128> >(int, int, bool, cuda::__4::always_true, cuda::__4::__detail::__return_type_wrapper<cudf::(anonymous namespace)::dst_buf_info, __nv_dl_wrapper_t<__nv_dl_tag<std::unique_ptr<cudf::(anonymous namespace)::packed_partition_buf_size_and_dst_buf_info, std::default_delete<cudf::(anonymous namespace)::packed_partition_buf_size_and_dst_buf_info> > (*)(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, unsigned long, int, unsigned long, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>), &cudf::(anonymous namespace)::compute_splits, 1u>, cudf::(anonymous namespace)::src_buf_info* const, int const, int* const, long* const, int> >, cudf::(anonymous namespace)::dst_buf_info*, cub::detail::transform::kernel_arg<cuda::__4::counting_iterator<unsigned long, __int128> >) [0x8542bb] in libcudf.so
=========         Host Frame: cudf::(anonymous namespace)::compute_splits(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, unsigned long, int, unsigned long, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x860d5b] in libcudf.so
=========         Host Frame: cudf::(anonymous namespace)::compute_num_bufs_and_splits(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x86216f] in libcudf.so
=========         Host Frame: cudf::detail::contiguous_split_state::contiguous_split_state(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, unsigned long, rmm::_RMM_26_8::cuda_stream_view, std::optional<cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible> >, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x86ce33] in libcudf.so
=========         Host Frame: cudf::detail::contiguous_split(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x8622db] in libcudf.so
=========         Host Frame: cudf::contiguous_split(cudf::table_view const&, std::vector<int, std::allocator<int> > const&, rmm::_RMM_26_8::cuda_stream_view, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>) [0x862b3f] in libcudf.so
=========         Host Frame: main [0xa5eb] in cugeo_geometry_cudf_libcudf_defect_reproducers
=========\x20
"""


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.fake = Path(self.directory.name) / "fake"
        write_python_executable(self.fake, FAKE, sys.executable)

    def tearDown(self):
        self.directory.cleanup()

    def check(self, defect, expect, *outputs, case=None, version="2026.3.0.0", rc=None, sanitizer=None,
              runner=str(RUNNER), binary=None, setup=()):
        """Run the checker; the fake's n-th run prints outputs[n]."""
        sanitizer = str(self.fake) if sanitizer is None else sanitizer
        command = [sys.executable, str(CHECK), "--defect", defect, "--expect", expect, "--sanitizer", sanitizer,
                   "--sanitizer-runner", runner, *(["--setup", *setup] if setup else []), "--",
                   str(self.fake) if binary is None else binary, case or defect]
        self.runs = Path(self.directory.name) / "runs"
        self.runs.unlink(missing_ok=True)
        self.memory = Path(self.directory.name) / "runs.memory"
        self.memory.unlink(missing_ok=True)
        env = dict(os.environ, CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY="0", FAKE_VERSION=version,
                   FAKE_OUTPUTS=json.dumps(outputs), FAKE_RUNS=str(self.runs), FAKE_RC="" if rc is None else str(rc))
        run = subprocess.run(command, capture_output=True, text=True, env=env)
        return run.returncode, run.stdout

    def test_contiguous_split_present_and_fixed(self):
        packed = [SPLIT_PACKED.replace("size 64 bytes", f"size {size} bytes") for size in (192, 256)]
        for reports in ((SPLIT_METADATA,), (SPLIT_DESTINATIONS,), tuple(packed),
                        (SPLIT_METADATA, SPLIT_DESTINATIONS, *packed)):
            with self.subTest(reports=len(reports)):
                output = initcheck(*reports, case="contiguous-split")
                self.assertEqual(self.check("contiguous-split", "present", output)[0], 0)
                self.assertEqual(self.check("contiguous-split", "fixed", output)[0], 1)
        grouped = (SPLIT_METADATA.replace("size 83968 bytes", "size 83,968 bytes"),
                   SPLIT_DESTINATIONS.replace("size 81920 bytes", "size 81,920 bytes"))
        for grouped_report in grouped:
            with self.subTest(grouped=grouped_report.splitlines()[0]):
                output = initcheck(grouped_report, case="contiguous-split")
                self.assertEqual(self.check("contiguous-split", "present", output)[0], 0)
                self.assertEqual(self.check("contiguous-split", "fixed", output)[0], 1)
        elsewhere = report("host", "cudf::detail::cuda_memcpy_async_impl()",
                           "cudf::(anonymous namespace)::compute_splits() of size 83,968 bytes")
        for expect in ("present", "fixed"):
            with self.subTest(grouped_outside_header=expect):
                self.assertEqual(self.check("contiguous-split", expect,
                                            initcheck(elsewhere, case="contiguous-split"))[0], 2)
        clean = initcheck(case="contiguous-split")
        self.assertEqual(self.check("contiguous-split", "fixed", clean)[0], 0)
        status, output = self.check("contiguous-split", "present", clean)
        self.assertEqual(status, 1)
        self.assertIn("libcudf no longer shows contiguous-split", output)
        for width in (1, 4, 8):
            companion = SPLIT_SIZING.replace("size 4 bytes", f"size {width} bytes", 1)
            for copy in (SPLIT_METADATA, SPLIT_DESTINATIONS, *packed):
                with self.subTest(width=width, copy=copy):
                    output = initcheck(copy, companion, case="contiguous-split")
                    self.assertEqual(self.check("contiguous-split", "present", output)[0], 0)
                    self.assertEqual(self.check("contiguous-split", "fixed", output)[0], 1)
            for expect in ("present", "fixed"):
                with self.subTest(width=width, companion_only=expect):
                    status, output = self.check("contiguous-split", expect,
                                                initcheck(companion, case="contiguous-split"))
                    self.assertEqual(status, 2)
                    self.assertIn("accompany no matching opaque-copy report", output)

    def test_contiguous_split_rejects_unknown_reports(self):
        unknown = (
            report("kernel", "cudf::detail::contiguous_split()"),
            report("host", "cudf::detail::contiguous_split()"),
            SPLIT_METADATA.replace("size 83968 bytes", "size 81920 bytes"),
            SPLIT_DESTINATIONS.replace("cuda_memcpy_async_impl", "unrelated_copy"),
            SPLIT_PACKED.replace("size 64 bytes", "size 320 bytes"),
            SPLIT_PACKED.replace("size 64 bytes", "size 192 bytes").replace("contiguousSplitPackedCopy", "otherCopy"),
            SPLIT_METADATA.replace("Host API memory access error", "Uninitialized __global__ memory read"),
            report("host", "unrelated_provider()"),
        )
        for extra in unknown:
            with self.subTest(report=extra):
                output = initcheck(SPLIT_METADATA, extra, case="contiguous-split")
                self.assertEqual(self.check("contiguous-split", "present", output)[0], 2)
        neighbors = {
            "wrong-kind": SPLIT_SIZING.replace("Uninitialized __global__ memory read",
                                               "Host API memory access error", 1),
            "unseen-width16": SPLIT_SIZING.replace("size 4 bytes", "size 16 bytes", 1),
            "adjacent-first-site": SPLIT_SIZING.replace("at void cub::detail::transform::transform_kernel<",
                                                        "at void unrelated_kernel<", 1),
            "wrong-result-type": SPLIT_SIZING.replace("dst_buf_info", "other_buf_info"),
            "adjacent-lambda": SPLIT_SIZING.replace("(instance 1)", "(instance 2)", 1),
            "missing-sizing-host-frame": "\n".join(
                line for line in SPLIT_SIZING.splitlines()
                if "Host Frame: cudf::(anonymous namespace)::compute_splits(" not in line) + "\n",
            "missing-public-provider-frame": "\n".join(
                line for line in SPLIT_SIZING.splitlines()
                if "Host Frame: cudf::contiguous_split(" not in line) + "\n",
            "missing-reproducer-boundary": "\n".join(
                line for line in SPLIT_SIZING.splitlines()
                if " in cugeo_geometry_cudf_libcudf_defect_reproducers" not in line) + "\n",
            "additional-consumer-frame": SPLIT_SIZING +
                "=========         Host Frame: consumer_query [0x10] in libcugeo_geometry_cudf.so\n",
        }
        for name, extra in neighbors.items():
            with self.subTest(neighbor=name):
                output = initcheck(SPLIT_METADATA, SPLIT_SIZING, extra, case="contiguous-split")
                self.assertEqual(self.check("contiguous-split", "present", output)[0], 2)

    def test_contiguous_split_requires_complete_output_and_case(self):
        output = initcheck(SPLIT_METADATA, SPLIT_SIZING, case="contiguous-split")
        invalid = (
            output.replace("contiguous-split: PASS", "other-case: PASS"),
            output.replace("contiguous-split: PASS", ""),
            output.replace("contiguous-split: PASS", "contiguous-split: PASS\nother-case: PASS"),
            output.replace("contiguous-split: PASS", "contiguous-split: PASS\ncontiguous-split: PASS"),
            initcheck(SPLIT_METADATA, case="contiguous-split", summary=False),
            initcheck(SPLIT_METADATA, case="contiguous-split", errors=2),
            output + "========= ERROR SUMMARY: 1 error\n",
            output + SPLIT_DESTINATIONS,
            output.replace("========= ERROR SUMMARY:", "========= 1 error was not printed\n========= ERROR SUMMARY:"),
        )
        for partial in invalid:
            with self.subTest(output=partial):
                self.assertEqual(self.check("contiguous-split", "present", partial)[0], 2)

    def test_contiguous_split_requires_consistent_terminal_status(self):
        output = initcheck(SPLIT_METADATA, SPLIT_SIZING, case="contiguous-split")
        for status in (0, 1, 143):
            with self.subTest(status=status):
                self.assertEqual(self.check("contiguous-split", "present", output, rc=status)[0], 2)
        self.assertEqual(self.check("contiguous-split", "fixed", initcheck(case="contiguous-split"), rc=9)[0], 2)

    def test_contiguous_split_unlimited_reports_and_absent_checker(self):
        output = initcheck(SPLIT_METADATA, case="contiguous-split")
        self.assertEqual(self.check("contiguous-split", "present", output)[0], 0)
        self.assertIn("--print-limit 0", self.runs.read_text())
        for sanitizer in ("", "checker-NOTFOUND"):
            with self.subTest(sanitizer=sanitizer):
                status, output = self.check("contiguous-split", "present", sanitizer=sanitizer)
                self.assertEqual(status, 77)
                self.assertIn("SKIP contiguous-split", output)

    def test_defect_present_as_expected(self):
        self.assertEqual(self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"))[0], 0)

    def test_defect_fixed_as_expected(self):
        self.assertEqual(self.check("copy-bitmask", "fixed", initcheck(case="copy-bitmask"))[0], 0)

    def test_defect_gone_while_expected_present(self):
        status, output = self.check("copy-bitmask", "present", initcheck(case="copy-bitmask"))
        self.assertEqual(status, 1)
        self.assertIn("libcudf no longer shows copy-bitmask", output)
        self.assertIn("--check-api-memory-access no", output)

    def test_defect_shown_while_listed_fixed(self):
        self.assertEqual(self.check("copy-bitmask", "fixed", initcheck(COPY, case="copy-bitmask"))[0], 1)

    def test_concatenate_payload_defect(self):
        output = initcheck(CONCATENATE, CONCATENATE, case="concatenate-null-payload")
        self.assertEqual(self.check("concatenate-null-payload", "present", output)[0], 0)
        status, printed = self.check("concatenate-null-payload", "fixed", output)
        self.assertEqual(status, 1)
        self.assertIn("shows concatenate-null-payload", printed)
        status, printed = self.check("concatenate-null-payload", "present", initcheck(case="concatenate-null-payload"))
        self.assertEqual(status, 1)
        self.assertIn("patches/README.md", printed)

    def test_parquet_entries_allow_each_other(self):
        output = initcheck(SCAN, DESCRIPTOR, case="parquet-read")
        self.assertEqual(self.check("parquet-page-count-scan", "present", output, case="parquet-read")[0], 0)
        self.assertEqual(self.check("parquet-page-descriptor", "present", output, case="parquet-read")[0], 0)

    def test_scalar_replacement_payload_defect(self):
        defect = "scalar-replace-null-payload"
        for storage, size in (("bool", 1), ("long", 8)):
            output = initcheck(report(f"Uninitialized __global__ memory read of size {size} bytes",
                                      f"cub::detail::transform::transform_kernel<replace_nulls_functor<{storage}>>()"),
                               case=defect)
            with self.subTest(storage=storage):
                self.assertEqual(self.check(defect, "present", output)[0], 0)
                self.assertEqual(self.check(defect, "fixed", output)[0], 1)
        clean = initcheck(case=defect)
        self.assertEqual(self.check(defect, "fixed", clean)[0], 0)
        status, printed = self.check(defect, "present", clean)
        self.assertEqual(status, 1)
        self.assertIn("drop the cugeo-geometry-velox patch cudf-26.12-scalar-replace-null-payload-load", printed)

    def test_scalar_replacement_rejects_other_reads_and_api_errors(self):
        defect = "scalar-replace-null-payload"
        for stray in (report("kernel", "replace_nulls_column_kernel_forwarder"),
                      report("kernel", "void cub::detail::transform::transform_kernel<cudf::detail::other_functor<bool>>()",
                             "cudf::replace_nulls"),
                      report("host", "replace_nulls_functor<bool>"),
                      report("Program hit cudaErrorInvalidValue on CUDA API call to cudaMemcpyAsync")):
            with self.subTest(report=stray):
                for expect in ("present", "fixed"):
                    self.assertEqual(self.check(defect, expect, initcheck(stray, case=defect))[0], 2)

    def test_scalar_replacement_copy_reports_are_no_observation(self):
        defect = "scalar-replace-null-payload"
        kernel = report("kernel", "cub::detail::transform::transform_kernel<replace_nulls_functor<bool>>()")
        copy = report("host", "rmm::device_buffer::device_buffer(void const*, unsigned long)",
                      "cudf::column::column(cudf::column_view)", "cudf::replace_nulls")
        for expect, reports in (("present", (kernel, copy)), ("fixed", (copy,))):
            with self.subTest(expect=expect):
                self.assertEqual(self.check(defect, expect, initcheck(*reports, case=defect))[0], 2)

    def test_untracked_scan_output_leaves_the_scan_defect_undecided(self):
        output = initcheck(UNTRACKED, UNTRACKED, DESCRIPTOR, case="parquet-read")
        for expect in ("present", "fixed"):
            with self.subTest(expect=expect):
                status, printed = self.check("parquet-page-count-scan", expect, output, case="parquet-read")
                self.assertEqual(status, 77)
                self.assertIn("SKIP parquet-page-count-scan: undecided on this device", printed)
                self.assertIn("2 reads of its output reported uninitialized", printed)

    def test_untracked_scan_output_does_not_hide_a_scan_report(self):
        output = initcheck(SCAN, UNTRACKED, DESCRIPTOR, case="parquet-read")
        self.assertEqual(self.check("parquet-page-count-scan", "present", output, case="parquet-read")[0], 0)
        self.assertEqual(self.check("parquet-page-count-scan", "fixed", output, case="parquet-read")[0], 1)

    def test_untracked_scan_output_leaves_the_descriptor_defect_decided(self):
        with_defect = initcheck(UNTRACKED, DESCRIPTOR, case="parquet-read")
        self.assertEqual(self.check("parquet-page-descriptor", "present", with_defect, case="parquet-read")[0], 0)
        self.assertEqual(self.check("parquet-page-descriptor", "fixed", with_defect, case="parquet-read")[0], 1)
        without = initcheck(UNTRACKED, case="parquet-read")
        self.assertEqual(self.check("parquet-page-descriptor", "fixed", without, case="parquet-read")[0], 0)

    def test_untracked_scan_output_outside_parquet_read_is_no_observation(self):
        output = initcheck(COPY, UNTRACKED, case="copy-bitmask")
        self.assertEqual(self.check("copy-bitmask", "present", output)[0], 2)

    def test_wrong_case_output_is_no_observation(self):
        output = initcheck(*[PAYLOAD] * 17, case="to-arrow-host-null-payload")
        self.assertEqual(self.check("copy-bitmask", "present", output)[0], 2)

    def test_pass_marker_without_sanitizer_summary_is_no_observation(self):
        self.assertEqual(self.check("copy-bitmask", "fixed", "copy-bitmask: PASS\n")[0], 2)

    def test_unknown_report_kind_is_no_observation(self):
        unknown = report("Program hit cudaErrorInvalidValue (error 1) on CUDA API call to cudaMemcpyAsync.")
        output = initcheck(COPY, unknown, case="copy-bitmask")
        self.assertEqual(self.check("copy-bitmask", "present", output)[0], 2)

    def test_summary_count_differs_from_reports_is_no_observation(self):
        output = initcheck(COPY, case="copy-bitmask", errors=2)
        self.assertEqual(self.check("copy-bitmask", "present", output)[0], 2)

    def test_unattributed_report_is_no_observation(self):
        stray = report("kernel", "cudf::detail::valid_if(int)")
        self.assertEqual(self.check("copy-bitmask", "present", initcheck(COPY, stray, case="copy-bitmask"))[0], 2)

    def test_failed_binary_is_no_observation(self):
        self.assertEqual(self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"), rc=1)[0], 2)

    def test_old_sanitizer_skips(self):
        status, output = self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"),
                                    version="2025.4.1.0")
        self.assertEqual(status, 77, output)
        self.assertRegex(output, r"^SKIP copy-bitmask: .*needs 2026.3 or newer")
        self.assertFalse(self.runs.exists())

    def test_missing_sanitizer_skips(self):
        for sanitizer in ("", "CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER-NOTFOUND"):
            with self.subTest(sanitizer=sanitizer):
                status, output = self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"),
                                            sanitizer=sanitizer)
                self.assertEqual(status, 77, output)
                self.assertRegex(output, r"^SKIP copy-bitmask: .*CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER")

    def test_a_sanitizer_that_cannot_run_is_no_observation(self):
        status, output = self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"),
                                    sanitizer=str(Path(self.directory.name) / "absent"))
        self.assertEqual(status, 2, output)
        self.assertIn("cannot run", output)

    def test_a_binary_that_cannot_start_is_no_observation(self):
        absent = str(Path(self.directory.name) / "absent")
        status, output = self.check("arrow-slice-bounds", "present", "arrow-slice-bounds: defect observed\n",
                                    binary=absent)
        self.assertEqual(status, 2, output)
        self.assertIn(f"arrow-slice-bounds cannot start: [Errno 2] No such file or directory: '{absent}'", output)
        status, output = self.check("parquet-page-descriptor", "present", initcheck(DESCRIPTOR, case="parquet-read"),
                                    case="parquet-read", binary=absent, setup=("parquet-write", "fixture.parquet"))
        self.assertEqual(status, 2, output)
        self.assertIn("no observation: setup cannot start", output)

    def test_verdict_defects_need_no_sanitizer(self):
        status, output = self.check("arrow-slice-bounds", "present", "arrow-slice-bounds: defect observed\n",
                                    sanitizer="")
        self.assertEqual(status, 0, output)

    def test_sanitizer_without_version_is_no_observation(self):
        self.assertEqual(self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"), version="")[0], 2)

    def test_malformed_version_is_no_observation(self):
        status, output = self.check("copy-bitmask", "fixed", initcheck(case="copy-bitmask"), version="2026.3garbage")
        self.assertEqual(status, 2)
        self.assertIn("no observation", output)

    def test_version_below_minimum_skips(self):
        self.assertEqual(self.check("copy-bitmask", "fixed", initcheck(case="copy-bitmask"), version="2026.2.9.0")[0],
                         77)

    def test_captured_parquet_reports_decide_both_entries(self):
        for release in ("26.08.01", "26.12"):
            output = (CAPTURED / f"parquet-read-libcudf-{release}.txt").read_text()
            for defect in ("parquet-page-count-scan", "parquet-page-descriptor"):
                with self.subTest(release=release, defect=defect):
                    self.assertEqual(self.check(defect, "present", output, case="parquet-read")[0], 0)
                    self.assertEqual(self.check(defect, "fixed", output, case="parquet-read")[0], 1)

    def test_captured_gb10_reports_decide_every_entry(self):
        parquet = (CAPTURED / "parquet-read-libcudf-26.10-gb10.txt").read_text()
        copy = (CAPTURED / "copy-bitmask-libcudf-26.10-gb10.txt").read_text()
        for defect, case, output in (("parquet-page-count-scan", "parquet-read", parquet),
                                     ("parquet-page-descriptor", "parquet-read", parquet),
                                     ("copy-bitmask", "copy-bitmask", copy)):
            for expect, status in (("present", 0), ("fixed", 1)):
                with self.subTest(defect=defect, expect=expect):
                    self.assertEqual(self.check(defect, expect, output, case=case)[0], status)

    def test_stripped_frames_attribute_only_the_page_offset_scan(self):
        stripped_scan = report("Uninitialized __global__ memory read of size 4 bytes\n=========     at void "
                               "cub::detail::scan::DeviceScanKernel<int *, cub::detail::InputValue<int, int *>>()",
                               "cudf::io::parquet::detail::reader_impl::read_compressed_data()")
        other_kernel = report("kernel", "cudf::io::parquet::detail::reader_impl::read_compressed_data()")
        read = "Uninitialized __global__ memory read of size 4 bytes\n=========     at void "
        near_misses = {
            "other kernel": report(read + "cub::detail::scan::DeviceReduceKernel<int *, "
                                   "cub::detail::InputValue<int, int *>>()",
                                   "cudf::io::parquet::detail::reader_impl::read_compressed_data()"),
            "other initial value": report(read + "cub::detail::scan::DeviceScanKernel<int *, "
                                          "cub::detail::InputValue<long, long *>>()",
                                          "cudf::io::parquet::detail::reader_impl::read_compressed_data()"),
            "other caller": report(read + "cub::detail::scan::DeviceScanKernel<int *, "
                                   "cub::detail::InputValue<int, int *>>()",
                                   "cudf::io::parquet::detail::reader_impl::setup_next_subpass()"),
        }
        for defect in ("parquet-page-count-scan", "parquet-page-descriptor"):
            with self.subTest(defect=defect):
                self.assertEqual(self.check(defect, "present", initcheck(stripped_scan, DESCRIPTOR,
                                                                         case="parquet-read"),
                                            case="parquet-read")[0], 0)
                self.assertEqual(self.check(defect, "present", initcheck(other_kernel, DESCRIPTOR,
                                                                         case="parquet-read"),
                                            case="parquet-read")[0], 2)
            for miss, scan in near_misses.items():
                with self.subTest(defect=defect, miss=miss):
                    self.assertEqual(self.check(defect, "present", initcheck(scan, DESCRIPTOR, case="parquet-read"),
                                                case="parquet-read")[0], 2)

    def test_initcheck_runs_with_the_integrated_memory_optimization_off(self):
        with mock.patch.dict(os.environ, {"LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION": "ON"}):
            self.assertEqual(self.check("parquet-page-descriptor", "present", initcheck(DESCRIPTOR, case="parquet-read"),
                                        case="parquet-read")[0], 0)
        self.assertEqual(self.memory.read_text().splitlines(), ["OFF"])

    def test_captured_gb300_reports_decide_the_descriptor_and_leave_the_scan_undecided(self):
        output = (CAPTURED / "parquet-read-libcudf-26.08.01-gb300.txt").read_text()
        for expect, status in (("present", 0), ("fixed", 1)):
            with self.subTest(expect=expect):
                self.assertEqual(self.check("parquet-page-descriptor", expect, output, case="parquet-read")[0], status)
                self.assertEqual(self.check("parquet-page-count-scan", expect, output, case="parquet-read")[0], 77)

    def test_initcheck_runs_through_the_runner_with_its_error_exitcode(self):
        self.assertEqual(self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"))[0], 0)
        self.assertEqual(self.runs.read_text().splitlines(),
                         [f"--tool initcheck --error-exitcode 9 --print-limit 100000 {self.fake} copy-bitmask"])

    def test_missing_runner_is_no_observation(self):
        status, output = self.check("copy-bitmask", "present", initcheck(COPY, case="copy-bitmask"), runner="")
        self.assertEqual(status, 2)
        self.assertIn("--sanitizer-runner", output)

    def test_an_attach_failure_is_graded_by_its_repeat(self):
        for expect, repeat in (("present", initcheck(COPY, case="copy-bitmask")),
                               ("fixed", initcheck(case="copy-bitmask"))):
            with self.subTest(expect=expect):
                status, output = self.check("copy-bitmask", expect, ATTACH_FAILURE, repeat)
                self.assertEqual(status, 0, output)
                self.assertEqual(len(self.runs.read_text().splitlines()), 2)
                self.assertRegex(output, r"(?m)^SANITIZER ATTACH RETRY: ")
        status, output = self.check("copy-bitmask", "fixed", ATTACH_FAILURE, initcheck(COPY, case="copy-bitmask"))
        self.assertEqual(status, 1, output)

    def test_two_attach_failures_are_no_observation(self):
        status, output = self.check("copy-bitmask", "fixed", ATTACH_FAILURE, ATTACH_FAILURE)
        self.assertEqual(status, 2, output)
        self.assertIn("exited 75", output)

    def test_a_status_that_disagrees_with_the_reports_is_no_observation(self):
        for rc, output in ((9, initcheck(case="copy-bitmask")), (0, initcheck(COPY, case="copy-bitmask"))):
            with self.subTest(rc=rc):
                self.assertEqual(self.check("copy-bitmask", "present", output, rc=rc)[0], 2)

    def test_slice_bounds_verdicts(self):
        self.assertEqual(self.check("arrow-slice-bounds", "present", "arrow-slice-bounds: defect observed\n")[0], 0)
        self.assertEqual(self.check("arrow-slice-bounds", "present", "arrow-slice-bounds: defect absent\n")[0], 1)
        self.assertEqual(self.check("arrow-slice-bounds", "fixed", "arrow-slice-bounds: defect absent\n")[0], 0)

    def test_minmax_allocation_failure_verdicts(self):
        defect = "minmax-allocation-failure"
        self.assertEqual(self.check(defect, "present", f"{defect}: defect observed\n")[0], 0)
        status, printed = self.check(defect, "present", f"{defect}: defect absent\n")
        self.assertEqual(status, 1)
        self.assertIn("drop the minmax-allocation-failure present expectation", printed)
        self.assertEqual(self.check(defect, "fixed", f"{defect}: defect absent\n")[0], 0)
        self.assertEqual(self.check(defect, "fixed", f"{defect}: defect observed\n")[0], 1)
        self.assertEqual(self.check(defect, "present", "arrow-slice-bounds: defect observed\n")[0], 2)
        self.assertFalse(self.runs.exists() and "--tool" in self.runs.read_text())

    def test_slice_bounds_without_its_verdict_is_no_observation(self):
        self.assertEqual(self.check("arrow-slice-bounds", "present", "copy-bitmask: PASS\n")[0], 2)
        self.assertEqual(self.check("arrow-slice-bounds", "present", "defect: observed\n")[0], 2)


if __name__ == "__main__":
    unittest.main()
