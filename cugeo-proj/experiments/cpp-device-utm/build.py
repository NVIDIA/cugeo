#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure and build the fused experiment while recording compile time."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_value(cache: str, name: str) -> str:
    prefix = f"{name}:"
    for line in cache.splitlines():
        if line.startswith(prefix):
            return line.split("=", 1)[1]
    return "unrecorded"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--architecture", default="89")
    arguments = parser.parse_args()
    source = Path(__file__).resolve().parent
    build = arguments.build.resolve()
    configure = [
        "cmake", "-S", str(source), "-B", str(build),
        f"-DCMAKE_PREFIX_PATH={arguments.prefix.resolve()}",
        f"-DCUGEO_PROJ_DEVICE_EXPERIMENT_CUDA_ARCHITECTURE={arguments.architecture}",
    ]
    started = time.perf_counter_ns()
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", str(build)], check=True)
    duration_ns = time.perf_counter_ns() - started
    runner = build / "cugeo-proj-device-utm-fused-runner"
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    record = {
        "schema": "cugeo.proj.cpp-device-utm-build-evidence.v1",
        "compile_time_status": "recorded",
        "configure_and_build_duration_ns": duration_ns,
        "cuda_compiler": cache_value(cache, "CMAKE_CUDA_COMPILER"),
        "cuda_architecture": arguments.architecture,
        "cxx_compiler": cache_value(cache, "CMAKE_CXX_COMPILER"),
        "runner_binary_sha256": sha256(runner),
        "environment_cudacxx": os.environ.get("CUDACXX", "unrecorded"),
    }
    (build / "build-evidence.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
