#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one leak-checked memcheck command and pass it with libcudf's default pinned pool reservation leaked.

    cudf_pinned_pool_memcheck.py [--expect-pool-leak] [--configured-4096 BUILD_IDENTITY] -- COMMAND...

COMMAND is a memcheck run through run_compute_sanitizer.sh, for example
``/bin/sh run_compute_sanitizer.sh compute-sanitizer --tool memcheck
--leak-check full --error-exitcode 9 BINARY ARG...``. Its output passes
through. CugeoGeometryCudfSanitizerTests.cmake states why the allowance exists
and when it goes.

The run passes with the allowance only when COMMAND exited with its
--error-exitcode and its output is a transcript the runner makes: either one
attempt, or a first attempt whose only diagnostics are a complete failure to
attach to the device, the runner's one "SANITIZER ATTACH RETRY:" line, and
the repeat, with no other line of the runner's own ("SANITIZER <WORDS>:").
A second retry line rejects the run. Lines end at "\n" alone.
The graded attempt must hold, as its "=========" lines, the banner, exactly
one leak record, "LEAK SUMMARY: N bytes leaked in 1 allocations" and "ERROR
SUMMARY: 1 error", and nothing else. The record is the allowed one when:

- its N bytes are P + 264 for a P that is a positive multiple of 256 and at
  most 64 MiB: cuDF's default initial pool size (0.5% of device memory,
  capped at 64 MiB, aligned to 256 bytes) plus RMM's aligned host
  allocation padding (256 bytes of alignment and an 8-byte offset);
- its first host frame is the pinned allocation, cuMemHostAlloc in
  libcuda or, where librmm links the CUDA runtime statically, cudaHostAlloc
  in librmm; later frames, in this order, are rmm
  ``mr::pinned_host_memory_resource::allocate``,
  ``mr::detail::pool_memory_resource_impl::initialize_pool`` and
  ``mr::pool_memory_resource::pool_memory_resource``, and
  ``cudf::get_pinned_memory_resource()`` in libcudf, with every frame
  between the first and the getter in librmm or libcudf.

With --configured-4096, the getter allowance is replaced by exactly 4360
bytes and the complete configured-initialization frame prefix from the qualified
approved libcudf/RMM image pair selected by its two complete library hashes.
Each pair is bound to its own prefix. BUILD_IDENTITY is the
existing cugeo-geometry-cudf-build-identity.json; its library paths and hashes must
match the actual files. Missing or inconsistent identities exit 2 before COMMAND
runs. A valid different image runs COMMAND strictly, without an allowance or an
expected-leak removal trigger. Only an approved pair with its own matching prefix can receive this allowance.
Library-relative offsets constrain the nine-frame prefix; application frames
after it are not constrained. An allowance for another image needs independent
qualification and authorization.

Exit status: COMMAND's own status unless the allowance applies; 0 when it
does; 2, before anything runs, without the ``--``, without a nonzero
--error-exitcode in COMMAND, or with one the runner exits with itself (2,
70, 75, 76, 77, 130, 143). With --expect-pool-leak, the allowed leak must be
there: a run that exits 0 without it exits 1 (cuDF no longer leaks the pool,
so the allowance and this check can go).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from native.source_closure_identity import load_build_identity

MAX_POOL = 64 * 1024 * 1024
POOL_ALIGNMENT = 256
HOST_ALLOCATION_PADDING = 256 + 8
ATTACH_RETRY = "SANITIZER ATTACH RETRY:"
# Every line run_compute_sanitizer.sh prints itself starts "SANITIZER <WORDS>:".
RUNNER_LINE = re.compile(r"^SANITIZER [A-Z ]+:")
# Statuses run_compute_sanitizer.sh and the skip stub exit with themselves; as
# an --error-exitcode they could not be told from a sanitizer finding.
RUNNER_STATUSES = frozenset({2, 70, 75, 76, 77, 130, 143})
BANNER = "========= COMPUTE-SANITIZER"
SEPARATOR = "========= "
NO_LEAK = "========= LEAK SUMMARY: 0 bytes leaked in 0 allocations"
ATTACH = ('========= Error: Device not supported. Please refer to the "Supported Devices" section of the '
          "sanitizer documentation")
LEAKED = re.compile(r"^========= Leaked ([0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+) bytes at 0x[0-9a-f]+$")
BACKTRACE = "=========     Saved host backtrace up to driver entry point at allocation time"
FRAME = re.compile(r"^=========         Host Frame: (.*) in (\S+)$")
CUDA_DRIVER = re.compile(r"^libcuda\.so(\.[0-9]+)*$")
LIBRMM = re.compile(r"^librmm\.so(\.[0-9]+)*$")
LIBCUDF = re.compile(r"^libcudf\.so(\.[0-9]+)*$")
OWN_LIBRARY = re.compile(r"^lib(rmm|cudf)\.so(\.[0-9]+)*$")
RMM = r"rmm::(_RMM_[0-9_]+::)?mr::"
# The pinned allocation: the driver's, or the CUDA runtime's where librmm links
# that runtime statically.
ALLOCATIONS = ((re.compile(r"^cuMemHostAlloc "), CUDA_DRIVER), (re.compile(r"^cudaHostAlloc "), LIBRMM))
PATH = (
    (re.compile(rf"^{RMM}pinned_host_memory_resource::allocate\("), OWN_LIBRARY),
    (re.compile(rf"^{RMM}detail::pool_memory_resource_impl::initialize_pool\("), OWN_LIBRARY),
    (re.compile(rf"^{RMM}pool_memory_resource::pool_memory_resource\("), OWN_LIBRARY),
    (re.compile(r"^cudf::get_pinned_memory_resource\(\) "), LIBCUDF),
)

# Qualified configured initialization; offsets identify the observed library path.
CONFIGURED_PROFILES = {
    (
        '74917d18b8c5fceec4c7f48d9a6b27eac7574a98763de8b2fe418d2fa8a06b7d',
        '051036b405d4c6ac9eb66ad350d73f2aeeaa6f290b63a0de8112d20fec9de678',
    ): (
        ('cudaHostAlloc [0xa9c49]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::pinned_host_memory_resource::allocate(cuda::__4::stream_ref, unsigned '
         'long, unsigned long) [0x57a8a]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::block_from_upstream(unsigned long, '
         'cuda::__4::stream_ref) [0x4d226]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::try_to_expand(unsigned long, '
         'unsigned long, cuda::__4::stream_ref) [0x4d3da]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::initialize_pool(unsigned long, '
         'std::optional<unsigned long>) [0x4d9f6]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::pool_memory_resource_impl(cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>,'
         ' unsigned long, std::optional<unsigned long>) [0x4e262]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::pool_memory_resource::pool_memory_resource(cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>,'
         ' unsigned long, std::optional<unsigned long>) [0x57352]', 'librmm.so'),
        ('cudf::(anonymous namespace)::make_default_pinned_mr(std::optional<unsigned long>) '
         '[0x4693ddb]', 'libcudf.so'),
        ('cudf::config_default_pinned_memory_resource(cudf::pinned_mr_options const&) [0x4694282]', 'libcudf.so'),
    ),
    (
        'd5be7a1590629598b3d933c6cbd3de33f84c00bcf350ae35429ca1a8e5865ab7',
        '621c003dee8618d8d9d761c49d0f6f915a6a564eb1a0cda414e3222ba3e8d11c',
    ): (
        ('cudaHostAlloc [0xac9af]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::pinned_host_memory_resource::allocate(cuda::__4::stream_ref, unsigned '
         'long, unsigned long) [0x614e3]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::block_from_upstream(unsigned long, '
         'cuda::__4::stream_ref) [0x549d7]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::try_to_expand(unsigned long, '
         'unsigned long, cuda::__4::stream_ref) [0x54ba7]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::initialize_pool(unsigned long, '
         'std::optional<unsigned long>) [0x550bb]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::detail::pool_memory_resource_impl::pool_memory_resource_impl(cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>,'
         ' unsigned long, std::optional<unsigned long>) [0x55b17]', 'librmm.so'),
        ('rmm::_RMM_26_10::mr::pool_memory_resource::pool_memory_resource(cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>,'
         ' unsigned long, std::optional<unsigned long>) [0x60c43]', 'librmm.so'),
        ('cudf::(anonymous namespace)::make_default_pinned_mr(std::optional<unsigned long>) '
         '[0x3c1dd3f]', 'libcudf.so'),
        ('cudf::config_default_pinned_memory_resource(cudf::pinned_mr_options const&) [0x3c1e33f]', 'libcudf.so'),
    ),
}


def configured_profile(identity: Path) -> tuple[tuple[str, str], ...] | None:
    """Returns the prefix bound to the validated image pair, or None; raises ValueError for invalid inputs."""
    try:
        data = load_build_identity(identity)
        if data["package"] != "cugeo-geometry-cudf":
            raise ValueError("invalid selected library identity")
        images = []
        for name in ("libcudf", "rmm"):
            components = [c for c in data["components"] if c["name"] == name]
            if len(components) != 1:
                raise ValueError("invalid selected library identity")
            properties = components[0]["properties"]
            paths = [p["value"] for p in properties if p["key"] == "library.realpath"]
            hashes = [p["value"] for p in properties if p["key"] == "library.sha256"]
            if (len(paths) != 1 or len(hashes) != 1 or not isinstance(hashes[0], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", hashes[0]) or not Path(paths[0]).is_absolute()):
                raise ValueError("invalid selected library identity")
            with Path(paths[0]).open("rb") as library:
                if hashlib.file_digest(library, "sha256").hexdigest() != hashes[0]:
                    raise ValueError("invalid selected library identity")
            images.append(hashes[0])
        return CONFIGURED_PROFILES.get(tuple(images))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError("Invalid configured-4096 libcudf/RMM image identity") from error


def error_exitcode(command: list[str]) -> int | None:
    for argument, value in zip(command, command[1:]):
        if argument == "--error-exitcode":
            return int(value)
    for argument in command:
        if argument.startswith("--error-exitcode="):
            return int(argument.removeprefix("--error-exitcode="))
    return None


def allowed_size(size: int, configured_4096: bool = False) -> bool:
    if configured_4096:
        return size == 4096 + HOST_ALLOCATION_PADDING
    pool = size - HOST_ALLOCATION_PADDING
    return 0 < pool <= MAX_POOL and pool % POOL_ALIGNMENT == 0


def allowed_frames(frames: list[tuple[str, str]], configured_prefix: tuple[tuple[str, str], ...] | None = None) -> bool:
    if configured_prefix is not None:
        return tuple(frames[:len(configured_prefix)]) == configured_prefix
    if not frames or not any(function.match(frames[0][0]) and library.match(frames[0][1])
                             for function, library in ALLOCATIONS):
        return False
    position = 0
    for function, library in frames[1:]:
        if not OWN_LIBRARY.match(library):
            return False
        expected_function, expected_library = PATH[position]
        if expected_function.match(function):
            if not expected_library.match(library):
                return False
            position += 1
            if position == len(PATH):
                return True
    return False


def attach_failure(lines: list[str]) -> bool:
    """Whether LINES are one complete attempt that only failed to attach to the device."""
    diagnostics = [line for line in lines if line.startswith("=========")]
    attaches = diagnostics.count(ATTACH)
    noun = "error" if attaches == 1 else "errors"
    return (attaches > 0 and diagnostics[:1] == [BANNER]
            and diagnostics[-1:] == [f"========= ERROR SUMMARY: {attaches} {noun}"]
            and all(line in (ATTACH, SEPARATOR, NO_LEAK) for line in diagnostics[1:-1]))


def graded_attempt(output: str) -> str | None:
    """The output of the attempt the runner graded, or None when the transcript is not one the runner makes.

    The runner prints at most one "SANITIZER ATTACH RETRY:" line, between a first attempt that only
    failed to attach and the repeat; it prints no other line of its own before a status that can be a
    finding. Lines end at "\n" alone, as the runner's grep reads them.
    """
    lines = output.split("\n")
    retries = [index for index, line in enumerate(lines) if line.startswith(ATTACH_RETRY)]
    if len(retries) > 1 or sum(bool(RUNNER_LINE.match(line)) for line in lines) != len(retries):
        return None
    if retries and not attach_failure(lines[:retries[0]]):
        return None
    return "\n".join(lines[retries[0] + 1:] if retries else lines)


def allowed_leak(output: str, configured_prefix: tuple[tuple[str, str], ...] | None = None) -> int | None:
    """The leaked byte count when the run's only finding is the allowed leak, else None."""
    lines = [line for line in output.split("\n") if line.startswith("=========")]
    leaked = LEAKED.match(lines[1]) if len(lines) > 1 else None
    if not leaked or lines[0] != BANNER or lines[2:3] != [BACKTRACE]:
        return None
    size = int(leaked.group(1).replace(",", ""))
    tail = [SEPARATOR, f"========= LEAK SUMMARY: {size} bytes leaked in 1 allocations",
            "========= ERROR SUMMARY: 1 error"]
    frames = [FRAME.match(line) for line in lines[3:-len(tail)]]
    if lines[-len(tail):] != tail or None in frames or not allowed_size(size, configured_prefix is not None):
        return None
    return size if allowed_frames([(frame.group(1), frame.group(2)) for frame in frames], configured_prefix) else None


def parse_command_line(argv: list[str]) -> tuple[bool, Path | None, list[str]]:
    """Returns --expect-pool-leak, the optional configured build-identity path and COMMAND after ``--``.

    ``argv`` holds the words after the script's name. Exits with status 2 and a usage message, before
    anything runs, on a command line that the module docstring says exits 2."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--expect-pool-leak", action="store_true")
    parser.add_argument("--configured-4096", type=Path, metavar="BUILD_IDENTITY")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("missing -- COMMAND")
    command = args.command[1:]
    reported = error_exitcode(command)
    if not reported:
        parser.error("COMMAND sets no nonzero --error-exitcode")
    if reported in RUNNER_STATUSES:
        parser.error(f"--error-exitcode {reported} is a status run_compute_sanitizer.sh exits with itself")
    return args.expect_pool_leak, args.configured_4096, command


def main() -> int:
    expect_pool_leak, configured_4096, command = parse_command_line(sys.argv[1:])
    try:
        profile = None if configured_4096 is None else configured_profile(configured_4096)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    reported = error_exitcode(command)
    run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = run.stdout.decode(errors="replace")
    sys.stdout.write(output)
    sys.stdout.flush()
    if configured_4096 is not None and profile is None:
        return run.returncode
    if run.returncode == 0 and expect_pool_leak:
        print("cuDF's default pinned pool no longer leaks its reservation: remove the libcudf pinned pool "
              "memcheck allowance and this check")
        return 1
    if run.returncode != reported:
        return run.returncode
    attempt = graded_attempt(output)
    size = None if attempt is None else allowed_leak(attempt, profile)
    if size is None:
        return run.returncode
    print(f"SANITIZER ALLOWED LEAK: {size} bytes of libcudf's default pinned pool reservation, "
          "never freed by cuDF; no other finding")
    return 0


if __name__ == "__main__":
    sys.exit(main())
