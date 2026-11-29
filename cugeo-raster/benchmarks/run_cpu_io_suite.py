#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run isolated CPU TIFF comparator processes and validate common outputs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any


def parse_csv(value: str, cast: Any = str) -> list[Any]:
    return [cast(part) for part in value.split(",") if part]


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(root: pathlib.Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=root, text=True, stderr=subprocess.DEVNULL
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("--backends", default="cugeo-raster,gdal,rasterio,tifffile")
    parser.add_argument("--operations", default="full,random")
    parser.add_argument("--threads", default="1")
    parser.add_argument("--request-sizes", default="512")
    parser.add_argument("--request-count", type=int, default=64)
    parser.add_argument("--codec-threads", default="1")
    parser.add_argument("--gdal-io", default="default")
    parser.add_argument("--gdal-cache-bytes", type=int, default=536870912)
    parser.add_argument("--cugeo-raster-cache-bytes", type=int, default=0)
    parser.add_argument("--cache-state", default="warm")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--extras-path", type=pathlib.Path)
    parser.add_argument("--cugeo-raster-library", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    benchmark = pathlib.Path(__file__).with_name("benchmark_cpu_io.py")
    paths = [path.resolve() for path in arguments.paths]
    for path in paths:
        if not path.is_file():
            parser.error(f"source does not exist: {path}")
    backends = parse_csv(arguments.backends)
    operations = parse_csv(arguments.operations)
    threads = parse_csv(arguments.threads, int)
    request_sizes = parse_csv(arguments.request_sizes, int)
    codec_threads = parse_csv(arguments.codec_threads)
    gdal_modes = parse_csv(arguments.gdal_io)
    cache_states = parse_csv(arguments.cache_state)
    allowed = {"cugeo-raster", "gdal", "rasterio", "tifffile"}
    if not set(backends) <= allowed:
        parser.error(f"backends must be selected from {sorted(allowed)}")

    identity = {
        "revision": git_output(root, "rev-parse", "HEAD"),
        "dirty": bool(git_output(root, "status", "--short")),
        "cargo_lock_sha256": sha256(root / "Cargo.lock"),
        "host": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "command": sys.argv,
        "started_unix_seconds": time.time(),
        "fixtures": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in paths
        ],
    }
    results: list[dict[str, Any]] = []
    default_gdal_mode = gdal_modes[0]
    default_codec_threads = codec_threads[0]
    for backend, operation, outer_threads, request_size, inner_threads, gdal_mode, cache_state in itertools.product(
        backends,
        operations,
        threads,
        request_sizes,
        codec_threads,
        gdal_modes,
        cache_states,
    ):
        if backend not in {"gdal", "rasterio"} and gdal_mode != default_gdal_mode:
            continue
        if backend == "cugeo-raster" and inner_threads != default_codec_threads:
            continue
        if backend == "tifffile" and operation != "full":
            results.append(
                {
                    "status": "unsupported",
                    "backend": backend,
                    "operation": operation,
                    "reason": "tifffile's documented Zarr partial-read adapter did not complete in the qualified environment",
                }
            )
            continue
        command = [
            sys.executable,
            str(benchmark),
            "--backend",
            backend,
            "--operation",
            operation,
            "--request-size",
            str(request_size),
            "--request-count",
            str(arguments.request_count),
            "--threads",
            str(outer_threads),
            "--codec-threads",
            str(inner_threads),
            "--iterations",
            str(arguments.iterations),
            "--warmup",
            str(arguments.warmup),
            "--seed",
            str(arguments.seed),
            "--cache-state",
            cache_state,
            "--cugeo-raster-cache-bytes",
            str(arguments.cugeo_raster_cache_bytes),
            "--gdal-cache-bytes",
            str(arguments.gdal_cache_bytes),
            "--gdal-io",
            gdal_mode,
            *map(str, paths),
        ]
        environment = os.environ.copy()
        search_paths = []
        if backend in {"rasterio", "tifffile"} and arguments.extras_path:
            search_paths.append(str(arguments.extras_path.resolve()))
        if backend == "cugeo-raster":
            search_paths.append(str(root))
            if arguments.cugeo_raster_library:
                environment["CUGEO_RASTER_LIBRARY"] = str(arguments.cugeo_raster_library.resolve())
        if search_paths:
            existing = environment.get("PYTHONPATH")
            environment["PYTHONPATH"] = os.pathsep.join(
                search_paths + ([existing] if existing else [])
            )
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=900,
        )
        invocation = {
            "backend_requested": backend,
            "operation_requested": operation,
            "threads_requested": outer_threads,
            "codec_threads_requested": inner_threads,
            "request_size_requested": request_size,
            "gdal_io_requested": gdal_mode,
            "cache_state_requested": cache_state,
            "process_wall_seconds": time.perf_counter() - started,
            "stderr": completed.stderr,
        }
        if completed.returncode == 0:
            try:
                result = json.loads(completed.stdout)
            except json.JSONDecodeError as error:
                result = {
                    "status": "invalid-output",
                    "error": str(error),
                    "stdout": completed.stdout,
                }
            else:
                result["status"] = "passed"
        else:
            unavailable = "ModuleNotFoundError" in completed.stderr or "ImportError" in completed.stderr
            result = {
                "status": "unavailable" if unavailable else "failed",
                "reason": (
                    "requested benchmark dependency is unavailable"
                    if unavailable
                    else "isolated benchmark process failed"
                ),
                "exit_code": completed.returncode,
                "stdout": completed.stdout,
            }
        result["invocation"] = invocation
        results.append(result)
        print(
            f"{backend} {operation} outer={outer_threads} codec={inner_threads} "
            f"size={request_size} io={gdal_mode} cache={cache_state}: {result['status']}",
            flush=True,
        )

    digest_groups: dict[str, dict[str, str]] = {}
    for result in results:
        if result.get("status") != "passed":
            continue
        workload = result["workload"]
        key = "|".join(
            map(
                str,
                (
                    workload["operation"],
                    workload["request_count"],
                    workload["request_size"],
                    workload["seed"],
                    workload["cache_state"],
                ),
            )
        )
        label = (
            f"{result['backend']}|outer={workload['threads']}|"
            f"codec={workload['codec_threads']}|"
            f"io={result['configuration']['gdal_io']}"
        )
        digest_groups.setdefault(key, {})[label] = result["correctness"]["canonical_sha256"]
    mismatches = {
        key: values
        for key, values in digest_groups.items()
        if len(set(values.values())) != 1
    }
    missing_common_contract = {}
    for key, values in digest_groups.items():
        labels = set(values)
        has_cugeo_raster = any(label.startswith("cugeo-raster-native|") for label in labels)
        has_comparator = any(
            not label.startswith("cugeo-raster-native|") for label in labels
        )
        if not has_cugeo_raster or not has_comparator:
            missing_common_contract[key] = {
                "has_cugeo_raster": has_cugeo_raster,
                "has_comparator": has_comparator,
            }
    requested_group_count = len(operations) * len(request_sizes) * len(cache_states)
    if len(digest_groups) < requested_group_count:
        missing_common_contract["missing-workload-groups"] = {
            "expected_at_least": requested_group_count,
            "actual": len(digest_groups),
        }
    report = {
        "schema_version": 1,
        "role": "cugeo-raster-wide-cpu-io-study",
        "identity": identity,
        "correctness": {
            "status": (
                "passed" if not mismatches and not missing_common_contract else "failed"
            ),
            "digest_groups": digest_groups,
            "mismatches": mismatches,
            "missing_common_contract": missing_common_contract,
        },
        "results": results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {arguments.output} with {len(results)} result records")
    if mismatches or missing_common_contract:
        raise SystemExit(
            "canonical outputs disagree or a cugeo-raster/comparator contract is missing"
        )


if __name__ == "__main__":
    main()
