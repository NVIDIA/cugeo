#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decide whether one libcudf defect is present, and compare with the expectation.

    libcudf_defect_check.py --defect NAME --expect present|fixed
        --sanitizer COMPUTE_SANITIZER --sanitizer-runner RUNNER
        [--setup ARG...] -- BINARY ARG...

The defects are the ones the cugeo-geometry-velox cuDF patch series
(backends/velox/patches/README.md) works around, copy-bitmask, for
which some cugeo-geometry-cudf initcheck entries disable Host API checks and WKB TYPE
uses a named external-defect classification with full checks, and the ones a
patch of backends/cudf/patches removes; BINARY is
cugeo_geometry_cudf_libcudf_defect_reproducers.

- arrow-slice-bounds and minmax-allocation-failure: BINARY prints
  "<defect>: defect observed" or "<defect>: defect absent".
- the others: BINARY runs under ``compute-sanitizer --tool initcheck
  --error-exitcode 9`` (contiguous-split owns a nondefault stream; the
  other cases use libcudf's default stream), where libcudf copies
  through cudaMemcpyAsync, with LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION=OFF,
  through RUNNER (run_compute_sanitizer.sh, which
  repeats a run that failed to attach to the device once). COMPUTE_SANITIZER
  must report version 2026.3 or newer. Only the output after the last
  "SANITIZER ATTACH RETRY:" line is graded. The run counts only when RUNNER
  exited 0 with no report or 9 with one or more, BINARY printed the case's
  own "<case>: PASS", and initcheck printed its ERROR SUMMARY with as many
  errors as reports were parsed. The check prints each retry line. Every
  report must be an uninitialized kernel read or a Host API access error;
  the defect is present when one matches the defect's signature, and a
  report that matches no signature of the case fails the check. A
  contiguous-split sizing-kernel report is attributed only at its precise
  provider-only transform and may accompany the required Host API copy
  observation. Sizing reports alone produce no observation.
  Attributing these companions establishes neither harmlessness nor a shared
  cause with the copy reports. A
  signature names the defect site's libcudf frames and, for builds that
  strip internal symbols (the RAPIDS wheels), the exported frames and the
  kernel that reach only that site. With the optimization on, an integrated
  device keeps the Parquet page descriptors in one pinned buffer and never
  copies them, so parquet-page-descriptor would show no report.
  parquet-read reports of reads of the page offsets the page-header
  decoder's scan writes (get_page_span_by_column) are attributed to
  initcheck itself: on some devices it does not record that scan's writes
  (GB300, sm_103: it reports every offset) and reports none of the scan's
  reads of its input, so where such reports appear and none of
  parquet-page-count-scan's does, that defect is undecided.

--setup runs BINARY with those arguments first, without the sanitizer (the
Parquet fixture).

Exit status: 0 when the observation equals --expect; 1 when it differs (with
--expect present: libcudf no longer shows the defect, so the patch and this
expectation can go); 2 when no observation was made: a sanitizer that cannot
run or prints no well-formed version, a BINARY that cannot start, a run that
failed to attach to the device twice, a failed or wrong case, an incomplete initcheck run, or a
report that is unrecognized or unattributed; 77 when the check cannot observe
the defect here: initcheck on this device cannot show it absent, or, for the
initcheck defects, COMPUTE_SANITIZER is empty, a CMake `-NOTFOUND` value or
older than 2026.3 (the check prints `SKIP <defect>: <why>`).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

MINIMUM_SANITIZER = (2026, 3)
KERNEL = "Uninitialized __global__ memory read"
HOST_API = "Host API memory access error"
SANITIZER_LINE = re.compile(r"^========= (\S.*)$", re.M)
SUMMARY = re.compile(r"^ERROR SUMMARY: (\d+) errors?$")
# compute-sanitizer groups the digits of an access size on some hosts ("83,968").
GROUPED_SIZE = re.compile(r"(?<=of size )\d{1,3}(?:,\d{3})+(?= bytes)")
ATTACH_RETRY = re.compile(r"^SANITIZER ATTACH RETRY:.*\n?", re.M)
# The --error-exitcode of an initcheck run that printed a report.
REPORTED = 9

# The Parquet page-header decoder: decode_page_headers in libcudf 26.08,
# the decode_page_headers_impl template from 26.10.
PAGE_HEADERS = ("parquet::detail::decode_page_headers(", "::decode_page_headers_impl<")
# The page-offset scan without decode_page_headers_impl's frames: the only
# exclusive scan of int* with an int* initial value under read_compressed_data
# in libcudf 26.08 to 26.12.
PAGE_OFFSET_SCAN = ("::DeviceScanKernel<", "cub::detail::InputValue<int, int *>",
                    "reader_impl::read_compressed_data(")
# Host copies under read_compressed_data: the page descriptors, and the column
# chunks, which the host uploaded whole before any kernel updated them.
READ_COMPRESSED = "reader_impl::read_compressed_data("
# defect -> (case BINARY runs, signature, defects the same run may also show)
# A signature is (report kind, alternatives of which one must appear); an
# alternative is a report substring or a tuple of substrings that all appear.
# The two-column, 256-partition diagnostic has 80-byte destination records:
# a combined metadata copy (83968 bytes), then 1024 records (81920 bytes).
# Require the metadata-copy leaf and extent, not a contiguous_split caller
# alone. Opaque copies are recognized only at the diagnostic's own leaf.
SPLIT_METADATA = (
    ("of size 83968 bytes", "cudf::detail::cuda_memcpy_async_impl(",
     "cudf::(anonymous namespace)::compute_splits("),
    ("of size 81920 bytes", "cudf::detail::cuda_memcpy_async_impl(",
     "cudf::detail::contiguous_split("),
)
SPLIT_PACKED = tuple((f"of size {size} bytes", "Host Frame: cudaMemcpyAsync ",
                      "::contiguousSplitPackedCopy(") for size in (192, 256))
CASES = {
    "contiguous-split": ("contiguous-split", (HOST_API, (*SPLIT_METADATA, *SPLIT_PACKED)), ()),
    "copy-bitmask": ("copy-bitmask", (HOST_API, ("cudf::detail::copy_bitmask", "cudf::copy_bitmask(",
                                                 "cudf::to_arrow_host")), ()),
    "to-arrow-host-null-payload": ("to-arrow-host-null-payload", (HOST_API, ("cudf::to_arrow_host",)), ()),
    "concatenate-null-payload": ("concatenate-null-payload", (KERNEL, ("fused_concatenate_kernel",)), ()),
    "scalar-replace-null-payload": ("scalar-replace-null-payload",
                                    (KERNEL, ("replace_nulls_functor<",)), ()),
    "parquet-page-count-scan": ("parquet-read", (KERNEL, (*PAGE_HEADERS, PAGE_OFFSET_SCAN)),
                                ("parquet-page-descriptor",)),
    "parquet-page-descriptor": ("parquet-read",
                                (HOST_API, (*PAGE_HEADERS, READ_COMPRESSED, "reader_impl::setup_next_subpass(",
                                            "::sort_pages(")),
                                ("parquet-page-count-scan",)),
}
# Reads of the page offsets the page-header decoder's exclusive scan writes,
# which initcheck reports uninitialized where it does not record the scan's
# writes; it then reports none of the scan's reads of its input either.
UNTRACKED_SCAN_OUTPUT = (KERNEL, ("::get_page_span_by_column",))
# case -> signatures of reports initcheck makes about its own tracking
TRACKING_GAPS = {"parquet-read": UNTRACKED_SCAN_OUTPUT}
# defect -> the tracking gap whose reports leave the defect's absence undecided
HIDDEN_BY = {"parquet-page-count-scan": UNTRACKED_SCAN_OUTPUT}
UNDECIDED = 77
# Defects BINARY decides itself, printing "<defect>: defect observed|absent".
VERDICTS = ("arrow-slice-bounds", "minmax-allocation-failure")
# defect -> what to drop once libcudf no longer shows it
REMEDY = {
    "contiguous-split": "the contiguous-split present expectation",
    "arrow-slice-bounds": "the patch cudf-26.12-arrow-mask-initialization",
    "minmax-allocation-failure": "the minmax-allocation-failure present expectation",
    "copy-bitmask": ("the cugeo-geometry-velox patch cudf-26.12-mask-copy-padding and --check-api-memory-access no "
                     "from the cugeo-geometry-cudf initcheck ctests, and the libcudf-copy-bitmask-padding declaration "
                     "of cugeo_geometry_cudf_live_wkb_type_test_initcheck"),
    "to-arrow-host-null-payload": "the patch cudf-26.12-arrow-null-payload-export",
    "parquet-page-count-scan": "the patch cudf-26.12-parquet-scan-initialization",
    "parquet-page-descriptor": "the patch cudf-26.12-parquet-page-descriptor-initialization",
    "concatenate-null-payload": ("the cugeo-geometry-velox patch cudf-26.12-concatenate-null-payload-load and the "
                                 "concatenate-null-payload row of backends/cudf/patches/README.md"),
    "scalar-replace-null-payload": "the cugeo-geometry-velox patch cudf-26.12-scalar-replace-null-payload-load",
}


class NoObservation(Exception):
    """The run cannot decide the defect; the message says why."""


class Undecided(Exception):
    """initcheck on this device cannot show the defect absent; the message says why."""


class SanitizerUnavailable(Exception):
    """No compute-sanitizer is configured, or it is older than MINIMUM_SANITIZER; the message says why."""


def split_sizing_metadata_read(report: str) -> bool:
    """The provider-only split-sizing transform, distinct from opaque-copy reports."""
    lines = report.splitlines()
    if len(lines) < 2 or not re.fullmatch(
            r"Uninitialized __global__ memory read of size (?:1|4|8) bytes", lines[0]):
        return False
    site = lines[1]
    if not all(part in site for part in (
            "at void cub::detail::transform::transform_kernel<",
            "::__return_type_wrapper<cudf::<unnamed>::dst_buf_info, cudf::<unnamed>::compute_splits(",
            ")::[lambda(unsigned long) (instance 1)]>")):
        return False
    frames = [line for line in lines if "Host Frame:" in line]
    if not frames or not all(re.search(
            r" in (?:libcudf\.so|cugeo_geometry_cudf_libcudf_defect_reproducers)$", line) for line in frames):
        return False
    return (any("Host Frame: cudf::(anonymous namespace)::compute_splits(" in line for line in frames)
            and any("Host Frame: cudf::contiguous_split(" in line for line in frames)
            and any("::src_buf_info* const" in line for line in frames)
            and any(" in cugeo_geometry_cudf_libcudf_defect_reproducers" in line for line in frames))


def matches(report: str, signature) -> bool:
    kind, alternatives = signature
    return report.startswith(kind) and any(
        all(part in report for part in ((alternative,) if isinstance(alternative, str) else alternative))
        for alternative in alternatives)


def sanitizer_version(sanitizer: str) -> tuple[int, ...]:
    if not sanitizer or sanitizer.endswith("-NOTFOUND"):
        raise SanitizerUnavailable("no compute-sanitizer configured; set CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER to 2026.3 "
                                   "or newer")
    try:
        run = subprocess.run([sanitizer, "--version"], capture_output=True, text=True)
    except OSError as error:
        raise NoObservation(f"compute-sanitizer {sanitizer} cannot run: {error}") from error
    found = re.search(r"^Version (\d+(?:\.\d+)+)(?: |$)", run.stdout, re.M)
    if run.returncode != 0 or not found:
        raise NoObservation(f"compute-sanitizer {sanitizer} printed no well-formed version")
    return tuple(int(part) for part in found.group(1).split("."))


def require_sanitizer(sanitizer: str, purpose: str) -> tuple[int, ...]:
    """`sanitizer`'s version; raise SanitizerUnavailable unless it is configured and at least MINIMUM_SANITIZER."""
    version = sanitizer_version(sanitizer)
    if version < MINIMUM_SANITIZER:
        raise SanitizerUnavailable(f"compute-sanitizer {sanitizer} is {version[0]}.{version[1]}; {purpose} needs "
                                   "2026.3 or newer (older versions do not record cudaMemcpyBatchAsync writes)")
    return version


def initcheck_reports(output: str) -> list[str]:
    """Split initcheck output into reports, each from its header to the next sanitizer header.

    A report header's access size printed with digit grouping ("of size
    83,968 bytes") is written ungrouped, so signatures match on every host;
    the rest of the report is unchanged.

    Raises NoObservation unless the output ends with an ERROR SUMMARY whose
    count equals the number of reports.
    """
    headers = list(SANITIZER_LINE.finditer(output))
    reports, summary = [], None
    for index, header in enumerate(headers):
        text = header.group(1)
        if text == "COMPUTE-SANITIZER":
            continue
        found = SUMMARY.match(text)
        if found:
            if summary is not None or index != len(headers) - 1:
                raise NoObservation("initcheck printed a repeated or nonterminal ERROR SUMMARY")
            summary = int(found.group(1))
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(output)
        first, _, rest = output[header.start() + len("========= "):end].partition("\n")
        reports.append(GROUPED_SIZE.sub(lambda size: size.group(0).replace(",", ""), first, count=1)
                       + ("\n" + rest if _ else ""))
    if summary is None:
        raise NoObservation("initcheck printed no ERROR SUMMARY")
    if summary != len(reports):
        raise NoObservation(f"initcheck summarized {summary} error(s) but printed {len(reports)} report(s)")
    return reports


def run_case(command: list[str], case: str, sanitizer: list[str], allowed: tuple[int, ...] = (0,),
             env: dict[str, str] | None = None) -> tuple[int, str]:
    try:
        run = subprocess.run([*sanitizer, *command], capture_output=True, text=True, env=env)
    except OSError as error:
        raise NoObservation(f"{case} cannot start: {error}") from error
    output = run.stdout + run.stderr
    if run.returncode not in allowed:
        raise NoObservation(f"{case} exited {run.returncode}:\n{output}")
    return run.returncode, output


def last_attempt(output: str) -> str:
    """The output after the last "SANITIZER ATTACH RETRY:" line, or all of it."""
    retries = list(ATTACH_RETRY.finditer(output))
    return output[retries[-1].end():] if retries else output


def observe(args, command: list[str]) -> bool:
    if args.defect not in VERDICTS:
        require_sanitizer(args.sanitizer, args.defect)
    if args.setup:
        run_case([command[0], *args.setup], "setup", [])
    if args.defect in VERDICTS:
        _, output = run_case(command, args.defect, [])
        found = re.search(rf"^{re.escape(args.defect)}: defect (observed|absent)$", output, re.M)
        if not found:
            raise NoObservation(f"no {args.defect} verdict:\n{output}")
        return found.group(1) == "observed"

    case, signature, others = CASES[args.defect]
    if not args.sanitizer_runner:
        raise NoObservation("no --sanitizer-runner (run_compute_sanitizer.sh) given")
    sanitizer = ["/bin/sh", args.sanitizer_runner, args.sanitizer, "--tool", "initcheck",
                 "--error-exitcode", str(REPORTED), "--print-limit", "0" if case == "contiguous-split" else "100000"]
    status, output = run_case(command, case, sanitizer, (0, REPORTED),
                              dict(os.environ, LIBCUDF_INTEGRATED_MEMORY_OPTIMIZATION="OFF"))
    for retry in ATTACH_RETRY.findall(output):
        print(retry, end="")
    output = last_attempt(output)
    if not re.search(rf"^{re.escape(case)}: PASS$", output, re.M):
        raise NoObservation(f"no '{case}: PASS' from the binary:\n{output}")
    if case == "contiguous-split" and re.findall(r"^([^:\n]+): PASS$", output, re.M) != [case]:
        raise NoObservation("contiguous-split printed conflicting or repeated case markers")
    reports = initcheck_reports(output)
    if (status == REPORTED) != bool(reports):
        raise NoObservation(f"initcheck exited {status} with {len(reports)} report(s)")
    unrecognized = [report for report in reports if not report.startswith((KERNEL, HOST_API))]
    if unrecognized:
        raise NoObservation(f"{len(unrecognized)} unrecognized initcheck report(s); first:\n{unrecognized[0]}")
    gap = TRACKING_GAPS.get(case)
    known = [signature, *(CASES[name][1] for name in others), *([gap] if gap else [])]
    sizing_reads = [report for report in reports
                    if args.defect == "contiguous-split" and split_sizing_metadata_read(report)]
    unattributed = [report for report in reports
                    if not any(matches(report, s) for s in known) and report not in sizing_reads]
    if unattributed:
        raise NoObservation(f"{len(unattributed)} initcheck report(s) outside {args.defect}; first:\n{unattributed[0]}")
    matching = sum(matches(report, signature) for report in reports)
    if sizing_reads and matching == 0:
        raise NoObservation("provider split-sizing reads accompany no matching opaque-copy report; "
                            "the copy-family defect's absence is not established")
    if sizing_reads:
        print(f"{len(sizing_reads)} provider split-sizing metadata-read reports accompany the copy defect")
    print(f"{matching} of {len(reports)} initcheck report(s) match {args.defect}")
    untracked = sum(matches(report, gap) for report in reports) if gap else 0
    if untracked:
        print(f"{untracked} initcheck report(s) read the page offsets of a scan whose writes initcheck did not record")
    if matching == 0 and untracked and HIDDEN_BY.get(args.defect) == gap:
        raise Undecided(f"initcheck did not record the page-offset scan's writes on this device ({untracked} reads of "
                        "its output reported uninitialized), so it cannot show that the scan no longer reads its "
                        "uninitialized terminal item")
    return matching > 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--defect", required=True, choices=sorted(REMEDY))
    parser.add_argument("--expect", required=True, choices=("present", "fixed"))
    parser.add_argument("--sanitizer", default="")
    parser.add_argument("--sanitizer-runner", default="")
    parser.add_argument("--setup", nargs="+", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing BINARY")
    try:
        present = observe(args, command)
    except NoObservation as error:
        print(f"{args.defect}: no observation: {error}")
        return 2
    except Undecided as error:
        print(f"SKIP {args.defect}: undecided on this device: {error}")
        return UNDECIDED
    except SanitizerUnavailable as error:
        print(f"SKIP {args.defect}: {error}")
        return UNDECIDED

    observed = "present" if present else "fixed"
    print(f"{args.defect}: {observed} (expected {args.expect})")
    if observed == args.expect:
        return 0
    if args.expect == "present":
        print(f"libcudf no longer shows {args.defect}: drop {REMEDY[args.defect]} once the libcudf floor "
              "includes the fix, and record the fix version in CUGEO_GEOMETRY_CUDF_LIBCUDF_DEFECT_FIX_VERSIONS "
              "or add the defect to CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS")
    else:
        print(f"libcudf shows {args.defect} although the linked libcudf version or "
              "CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS expects it fixed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
