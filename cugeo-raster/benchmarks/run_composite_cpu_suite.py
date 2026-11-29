#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare cugeo-raster streaming reducers with equivalent NumPy CPU methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any


WORKLOADS = {
    "first": "composite-first-valid",
    "mean": "composite-mean",
    "quantile": "composite-exact-quantile",
}


def parse_csv(value: str, cast: Any = str) -> list[Any]:
    return [cast(part) for part in value.split(",") if part]


def parse_shape(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x"))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("shape must be WIDTHxHEIGHT") from error
    if min(width, height) < 1:
        raise argparse.ArgumentTypeError("shape must be positive")
    return width, height


def run_json(
    command: list[str], root: pathlib.Path, environment: dict[str, str]
) -> dict[str, Any]:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=root,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=3600,
    )
    invocation = {
        "command": command,
        "exit_code": completed.returncode,
        "process_wall_seconds": time.perf_counter() - started,
        "stderr": completed.stderr,
    }
    if completed.returncode != 0:
        return {"status": "failed", "stdout": completed.stdout, "invocation": invocation}
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        return {
            "status": "invalid-output",
            "error": str(error),
            "stdout": completed.stdout,
            "invocation": invocation,
        }
    result["invocation"] = invocation
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cugeo-raster-binary", type=pathlib.Path, required=True)
    parser.add_argument("--shapes", default="256x256,1024x1024")
    parser.add_argument("--bands", type=int, default=3)
    parser.add_argument("--scenes", default="1,10,100")
    parser.add_argument("--reducers", default="first,mean,quantile")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--materialized-byte-limit", type=int, default=8 * 1024**3)
    parser.add_argument(
        "--library-path",
        type=pathlib.Path,
        action="append",
        default=[],
        help="directory to prepend to the native loader search path",
    )
    parser.add_argument("--output", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    shapes = [parse_shape(value) for value in parse_csv(arguments.shapes)]
    scenes = parse_csv(arguments.scenes, int)
    reducers = parse_csv(arguments.reducers)
    if not set(reducers) <= WORKLOADS.keys():
        parser.error(f"reducers must be selected from {sorted(WORKLOADS)}")
    results = []
    mismatches = []
    failures = []
    environment = os.environ.copy()
    if arguments.library_path:
        existing = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(path.resolve()) for path in arguments.library_path]
            + ([existing] if existing else [])
        )
    for width, height in shapes:
        for scene_count in scenes:
            for reducer in reducers:
                cugeo_raster_command = [
                    str(arguments.cugeo_raster_binary.resolve()),
                    "--backend",
                    "host",
                    "--workload",
                    WORKLOADS[reducer],
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--bands",
                    str(arguments.bands),
                    "--scenes",
                    str(scene_count),
                    "--warmup",
                    str(arguments.warmup),
                    "--iterations",
                    str(arguments.iterations),
                ]
                cugeo_raster_report = run_json(cugeo_raster_command, root, environment)
                if cugeo_raster_report.get("run_status") == "passed":
                    workload = cugeo_raster_report["workloads"][0]
                    cugeo_raster_result = {
                        "status": "passed",
                        "backend": "cugeo-raster-host",
                        "shape": [height, width, arguments.bands],
                        "scenes": scene_count,
                        "reducer": reducer,
                        "report": workload,
                        "identity": cugeo_raster_report["identity"],
                        "invocation": cugeo_raster_report["invocation"],
                    }
                else:
                    cugeo_raster_result = {
                        "status": "failed",
                        "backend": "cugeo-raster-host",
                        "shape": [height, width, arguments.bands],
                        "scenes": scene_count,
                        "reducer": reducer,
                        "report": cugeo_raster_report,
                    }
                results.append(cugeo_raster_result)
                if cugeo_raster_result["status"] != "passed":
                    failures.append(
                        {
                            "shape": [height, width, arguments.bands],
                            "scenes": scene_count,
                            "reducer": reducer,
                            "lane": "cugeo-raster-host",
                            "status": cugeo_raster_result["status"],
                        }
                    )
                algorithms = ["materialized"]
                if reducer != "quantile":
                    algorithms.insert(0, "streaming")
                for algorithm in algorithms:
                    numpy_command = [
                        sys.executable,
                        str(root / "benchmarks/benchmark_numpy_composite.py"),
                        "--reducer",
                        reducer,
                        "--algorithm",
                        algorithm,
                        "--width",
                        str(width),
                        "--height",
                        str(height),
                        "--bands",
                        str(arguments.bands),
                        "--scenes",
                        str(scene_count),
                        "--warmup",
                        str(arguments.warmup),
                        "--iterations",
                        str(arguments.iterations),
                        "--materialized-byte-limit",
                        str(arguments.materialized_byte_limit),
                    ]
                    numpy_report = run_json(numpy_command, root, environment)
                    numpy_report |= {
                        "shape": [height, width, arguments.bands],
                        "scenes": scene_count,
                        "reducer": reducer,
                    }
                    results.append(numpy_report)
                    if (
                        cugeo_raster_result["status"] == "passed"
                        and numpy_report.get("status") == "passed"
                    ):
                        expected = cugeo_raster_result["report"]["correctness"]["hashes"]
                        actual = numpy_report["correctness"]["hashes"]
                        comparable = {
                            key: value
                            for key, value in expected.items()
                            if key != "algorithm" and value is not None
                        }
                        actual_comparable = {key: actual[key] for key in comparable}
                        if comparable != actual_comparable:
                            mismatches.append(
                                {
                                    "shape": [height, width, arguments.bands],
                                    "scenes": scene_count,
                                    "reducer": reducer,
                                    "algorithm": algorithm,
                                    "cugeo-raster": comparable,
                                    "numpy": actual_comparable,
                                }
                            )
                if not any(
                    value.get("backend") == "numpy"
                    and value.get("status") == "passed"
                    and value.get("shape") == [height, width, arguments.bands]
                    and value.get("scenes") == scene_count
                    and value.get("reducer") == reducer
                    for value in results
                ):
                    failures.append(
                        {
                            "shape": [height, width, arguments.bands],
                            "scenes": scene_count,
                            "reducer": reducer,
                            "lane": "numpy",
                            "status": "no-passing-comparator",
                        }
                    )
                print(
                    f"{width}x{height} scenes={scene_count} reducer={reducer}: "
                    f"cugeo-raster={cugeo_raster_result['status']}",
                    flush=True,
                )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    report = {
        "schema_version": 1,
        "role": "cugeo-raster-temporal-composite-cpu-study",
        "revision": revision,
        "dirty": bool(subprocess.check_output(["git", "status", "--short"], cwd=root, text=True).strip()),
        "cargo_lock_sha256": hashlib.sha256((root / "Cargo.lock").read_bytes()).hexdigest(),
        "configuration": vars(arguments) | {
            "cugeo_raster_binary": str(arguments.cugeo_raster_binary),
            "output": str(arguments.output),
            "library_path": [str(path) for path in arguments.library_path],
        },
        "correctness": {
            "status": "passed" if not mismatches and not failures else "failed",
            "mismatches": mismatches,
            "failures": failures,
        },
        "results": results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {arguments.output} with {len(results)} records")
    if mismatches or failures:
        raise SystemExit("composite lane failed or cugeo-raster and NumPy outputs disagree")


if __name__ == "__main__":
    main()
