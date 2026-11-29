#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA-only production upload completion and isolated fault checks.

Builds the production CUDA translation unit through a test-only CUDA API
boundary. Normal cases can run separately under Compute Sanitizer. Every child
is bounded; missing CUDA exits 77, unknown or empty output fails. Call under the
repository GPU admission wrapper, as for tools/test-gpu.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess


ROOT = Path(__file__).resolve().parent.parent
NORMAL = (
    "normal", "ambient-local", "ambient-relaxed", "other-global",
    "other-thread-global", "other-local",
)
FAULTS = (
    "capture", "query-error", "exchange-error", "copy-error", "completion-error",
    "both-errors", "restore-error", "copy-restore-errors", "sticky-sample", "sticky-upload",
    "entry-post-error", "restore-post-error", "copy-restore-post-errors",
    "restore-retry-post-error",
)
ENTRY_FATAL = {"exchange-error", "entry-post-error"}
FATAL = {
    "completion-error", "both-errors", "restore-error", "copy-restore-errors",
    "restore-retry-post-error",
} | ENTRY_FATAL


def validate(mode: str, result: subprocess.CompletedProcess) -> None:
    lines = result.stdout.splitlines()
    if mode in FATAL:
        failure = "ENTRY_UNCERTAIN" if mode in ENTRY_FATAL else (
            "RESTORATION_UNCERTAIN" if "restore" in mode else "COMPLETION_UNCERTAIN"
        )
        copied = "COPY_ATTEMPTED" in lines
        if (
            result.returncode != -signal.SIGABRT
            or copied != (mode not in ENTRY_FATAL)
            or failure not in lines
            or (mode == "entry-post-error" and "REAL_ENTRY_EXCHANGED" not in lines)
            or any(line in lines for line in ("RETURNED", "HOST_RELEASED"))
        ):
            raise RuntimeError(f"{mode}: missing fail-stop before return/host release")
    elif result.returncode != 0 or lines.count(f"PASS {mode}") != 1:
        raise RuntimeError(f"{mode}: missing successful nonempty comparison")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir", type=Path,
        default=ROOT / "target/gpu-qualification/reflectance-upload",
    )
    parser.add_argument("--binary", type=Path, help="run an already compiled witness")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--cases", choices=("all", "normal", "fault"), default="all")
    parser.add_argument("--sanitizer", choices=("memcheck", "initcheck"))
    args = parser.parse_args()
    if args.sanitizer and args.cases != "normal":
        parser.error("sanitizers require --cases normal; fault cases run separately")
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    if args.binary:
        binary = args.binary.resolve(strict=True)
    else:
        args.build_dir.mkdir(parents=True, exist_ok=True)
        binary = args.build_dir.resolve() / "reflectance-upload-completion"
        compiler = os.environ.get("CUDACXX", str(cuda / "bin/nvcc"))
        archs = os.environ.get("CUGEO_RASTER_CUDA_ARCHS", "75,89").split(",")
        if not archs or any(not a.isdecimal() for a in archs):
            parser.error("CUGEO_RASTER_CUDA_ARCHS must be a nonempty comma-separated SM list")
        command = [
            compiler, "-std=c++17", "-O3", "--fmad=false", "--prec-div=true",
            "--prec-sqrt=true", "--cudart", "shared", "-Xcompiler=-Wall,-Wextra,-Werror",
        ]
        for arch in archs:
            command += ["-gencode", f"arch=compute_{arch},code=sm_{arch}"]
        command += [
            "-gencode", f"arch=compute_{archs[0]},code=compute_{archs[0]}",
            "-I" + str(ROOT / "extensions/sentinel2/kernels"),
            str(ROOT / "tests/reflectance_upload_completion.cu"), "-o", str(binary),
        ]
        subprocess.run(command, check=True, timeout=300)
        sources = (
            "extensions/sentinel2/kernels/surface_reflectance.cu", "kernels/cuda/terrain_sampling.cuh",
            "tests/reflectance_upload_completion.cu",
        )
        receipt = {
            "command": command,
            "sources": {
                path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                for path in sources
            },
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "compiler": subprocess.check_output([compiler, "--version"], text=True),
        }
        (binary.parent / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if args.compile_only:
        print(f"compiled {binary}")
        return 0
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    modes = {"all": NORMAL + FAULTS, "normal": NORMAL, "fault": FAULTS}[args.cases]
    if not modes:
        raise RuntimeError("empty case selection")
    for mode in modes:
        command = [str(binary), mode]
        if args.sanitizer:
            command = [
                os.environ.get("COMPUTE_SANITIZER", str(cuda / "bin/compute-sanitizer")),
                "--tool", args.sanitizer, "--error-exitcode=99",
            ] + command
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=60,
        )
        print(result.stdout, end="", flush=True)
        if result.returncode == 77 and any(
            line.startswith("SKIP ") for line in result.stdout.splitlines()
        ):
            return 77
        validate(mode, result)
        if args.sanitizer and result.stdout.splitlines().count(
            "========= ERROR SUMMARY: 0 errors"
        ) != 1:
            raise RuntimeError("missing unique clean Compute Sanitizer summary")
        print(f"validated {mode}", flush=True)
    print(f"upload completion: {len(modes)} cases passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
