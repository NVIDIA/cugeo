#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run isolated annual-state lanes and require exact product hash agreement."""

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


def run_lane(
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
    parser.add_argument("manifest", type=pathlib.Path)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--gdal-cache-max-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--extras-path", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]
    benchmark = pathlib.Path(__file__).with_name("benchmark_annual_state.py")
    environment = os.environ.copy()
    python_paths = [str(root)]
    if arguments.extras_path:
        python_paths.append(str(arguments.extras_path.resolve()))
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    results = []
    for backend in ("cugeo-raster", "rasterio"):
        result = run_lane(
            [
                sys.executable,
                str(benchmark),
                str(arguments.manifest.resolve()),
                "--backend",
                backend,
                "--tile-size",
                str(arguments.tile_size),
                "--warmup",
                str(arguments.warmup),
                "--iterations",
                str(arguments.iterations),
                "--gdal-cache-max-bytes",
                str(arguments.gdal_cache_max_bytes),
            ],
            root,
            environment,
        )
        results.append(result)
        print(f"annual-state {backend}: {result.get('status')}", flush=True)
    passed = all(result.get("status") == "passed" for result in results)
    hashes = [result.get("correctness", {}).get("hashes") for result in results]
    match = passed and hashes[0] == hashes[1]
    report = {
        "schema_version": 1,
        "role": "annual-state-mosaic-suite",
        "identity": {
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--short"], cwd=root, text=True).strip()),
            "cargo_lock_sha256": sha256_file(root / "Cargo.lock"),
            "host": platform.node(),
            "python": sys.version,
        },
        "manifest": str(arguments.manifest.resolve()),
        "correctness": {
            "status": "passed" if match else "failed",
            "hashes_match": match,
            "lane_hashes": {result.get("backend", f"lane-{index}"): hashes[index] for index, result in enumerate(results)},
        },
        "results": results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {arguments.output}")
    if not match:
        raise SystemExit("annual-state lanes failed or produced different product hashes")


if __name__ == "__main__":
    main()
