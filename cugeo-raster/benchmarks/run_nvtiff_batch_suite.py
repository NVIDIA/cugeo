#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Correctness-gate concurrent nvTIFF prepared decodes with GDAL oracles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_json(
    command: list[str], root: pathlib.Path, environment: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=root,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=1800,
    )
    invocation = {
        "command": command,
        "exit_code": completed.returncode,
        "process_wall_seconds": time.perf_counter() - started,
        "stderr": completed.stderr,
    }
    if completed.returncode != 0:
        raise RuntimeError(
            f"runner failed ({completed.returncode}): {' '.join(command)}\n{completed.stderr}\n{completed.stdout}"
        )
    return json.loads(completed.stdout), invocation


def gpu_preflight() -> dict[str, Any]:
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,pstate,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        applications = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        time.sleep(0.25)
        confirmation = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,pstate,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        return {"status": "unavailable", "reason": "nvidia-smi was not found"}
    if query.returncode != 0:
        return {"status": "unavailable", "stderr": query.stderr}
    if applications.returncode != 0 or confirmation.returncode != 0:
        return {
            "status": "unavailable",
            "reason": "GPU exclusivity or stability query failed",
            "stderr": applications.stderr + confirmation.stderr,
        }
    lines = [line.strip() for line in query.stdout.splitlines() if line.strip()]
    confirmation_lines = [
        line.strip() for line in confirmation.stdout.splitlines() if line.strip()
    ]
    app_lines = [line.strip() for line in applications.stdout.splitlines() if line.strip()]
    utilizations = []
    for line in lines + confirmation_lines:
        fields = [part.strip() for part in line.split(",")]
        try:
            utilizations.append(int(fields[4]))
        except (IndexError, ValueError):
            utilizations.append(100)
    first_pstates = [
        fields[3].strip() if len(fields) > 3 else "unknown"
        for fields in (line.split(",") for line in lines)
    ]
    second_pstates = [
        fields[3].strip() if len(fields) > 3 else "unknown"
        for fields in (line.split(",") for line in confirmation_lines)
    ]
    changing_power_state = first_pstates != second_pstates
    contended = (
        bool(app_lines)
        or any(value > 10 for value in utilizations)
        or changing_power_state
    )
    return {
        "status": "deferred-contended" if contended else "quiescent",
        "gpu": lines,
        "gpu_confirmation": confirmation_lines,
        "compute_applications": app_lines,
        "utilization_threshold_percent": 10,
        "changing_power_state": changing_power_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--bands", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--benchmark-binary", type=pathlib.Path)
    parser.add_argument("--extras-path", type=pathlib.Path)
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    if len(arguments.paths) < 2:
        parser.error("at least two independent-file lanes are required")
    if min(arguments.width, arguments.height, arguments.bands, arguments.iterations) < 1:
        parser.error("shape and iterations must be positive")
    root = pathlib.Path(__file__).resolve().parents[1]
    paths = [path.resolve() for path in arguments.paths]
    for path in paths:
        if not path.is_file():
            parser.error(f"input does not exist: {path}")
    preflight = gpu_preflight()
    if preflight["status"] != "quiescent" and not arguments.allow_contended:
        report = {
            "schema_version": 1,
            "role": "nvtiff-independent-stream-suite",
            "status": (
                "deferred-contended"
                if preflight["status"] == "deferred-contended"
                else "unsupported"
            ),
            "reason": "GPU is unavailable or failed the quiescence preflight",
            "gpu_preflight": preflight,
            "results": [],
        }
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"wrote deferred result to {arguments.output}")
        return

    environment = os.environ.copy()
    if arguments.extras_path:
        current = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(arguments.extras_path.resolve())] + ([current] if current else [])
        )
    oracle_results = []
    oracle = root / "benchmarks/benchmark_gdal_oracle.py"
    for path in paths:
        result, invocation = run_json(
            [
                sys.executable,
                str(oracle),
                str(path),
                "--warmup",
                "0",
                "--iterations",
                "1",
                "--reuse-output",
            ],
            root,
            environment,
        )
        result["invocation"] = invocation
        oracle_results.append(result)
    expected_shape = (arguments.width, arguments.height, arguments.bands)
    for result in oracle_results:
        metadata = result["metadata"]
        actual_shape = (metadata["width"], metadata["height"], metadata["bands"])
        if actual_shape != expected_shape or metadata["dtype"] != "UInt16":
            raise RuntimeError(
                "nvTIFF batch contract requires every input to be the declared "
                f"UInt16 shape {expected_shape}; got {actual_shape} {metadata['dtype']} "
                f"for {result['path']}"
            )
    if arguments.benchmark_binary:
        benchmark_command = [str(arguments.benchmark_binary.resolve())]
    else:
        benchmark_command = [str(root / "benchmarks/run_nvtiff_batch.sh")]
    gpu_result, gpu_invocation = run_json(
        benchmark_command
        + [
            str(arguments.width),
            str(arguments.height),
            str(arguments.bands),
            str(arguments.iterations),
            *map(str, paths),
        ],
        root,
        environment,
    )
    gpu_result["invocation"] = gpu_invocation
    expected = [result["read"]["fnv1a64_le_v1"] for result in oracle_results]
    actual = gpu_result["output_hashes"]
    hashes_match = expected == actual
    contaminated = preflight["status"] != "quiescent"
    report = {
        "schema_version": 1,
        "role": "nvtiff-independent-stream-suite",
        "status": "contaminated" if contaminated and hashes_match else ("passed" if hashes_match else "failed"),
        "reason": (
            "correctness passed, but timing was forced after a failed quiescence preflight"
            if contaminated and hashes_match
            else (None if hashes_match else "nvTIFF decoded hashes differ from the GDAL oracles")
        ),
        "identity": {
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--short"], cwd=root, text=True).strip()),
            "cargo_lock_sha256": sha256_file(root / "Cargo.lock"),
            "host": platform.node(),
            "python": sys.version,
        },
        "gpu_preflight": preflight,
        "fixtures": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in paths
        ],
        "correctness": {
            "status": "passed" if hashes_match else "failed",
            "algorithm": "fnv1a64-le-v1",
            "expected": expected,
            "actual": actual,
        },
        "gpu_result": gpu_result,
        "oracle_results": oracle_results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {arguments.output}")
    if not hashes_match:
        raise SystemExit("nvTIFF decoded hashes differ from the GDAL oracles")


if __name__ == "__main__":
    main()
