#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure the two supported host concurrency ownership patterns.

The shared-plan case exercises the mutex-protected PROJ executor.  The
per-worker case gives each worker its own public ``Transformer`` and therefore
its own PROJ executor.  Planning, allocation, and result hashing stay outside
the timed transformation boundary.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

from ..paths import ROOT, prepare_output


SEED = 0xC0A7_2026
DEFAULT_OUTPUT = ROOT / ".local-evidence/host-proj-concurrency.json"


class BenchmarkError(RuntimeError):
    """The benchmark prerequisite or correctness contract failed."""


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint(*arrays: Any) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = array if array.flags.c_contiguous else array.copy(order="C")
        digest.update(memoryview(contiguous).cast("B"))
    return f"sha256:{digest.hexdigest()}"


def _nearest_rank_percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise BenchmarkError("cannot summarize an empty sample")
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * fraction) - 1)
    return float(ordered[index])


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "samples": len(values),
        "raw_milliseconds": values,
        "median_milliseconds": float(statistics.median(values)),
        "p95_milliseconds": _nearest_rank_percentile(values, 0.95),
    }


def _rss_bytes() -> int | None:
    try:
        resident_pages = int(pathlib.Path("/proc/self/statm").read_text().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _git(command: list[str]) -> str:
    result = subprocess.run(
        ["git", *command], cwd=ROOT, text=True, capture_output=True, check=True
    )
    return result.stdout.rstrip("\n")


def _file_text(path: pathlib.Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _one_transform(transformer: Any, x: Any, y: Any, validity: Any) -> tuple[Any, ...]:
    return transformer.transform(x, y, validity=validity, return_status=True)


def _timed(call: Callable[[], Any]) -> tuple[float, Any]:
    start = time.perf_counter_ns()
    value = call()
    return (time.perf_counter_ns() - start) / 1_000_000.0, value


def _thread_round(
    executor: concurrent.futures.ThreadPoolExecutor,
    transformers: list[Any],
    x: Any,
    y: Any,
    validity: Any,
) -> tuple[float, list[float], list[tuple[Any, ...]]]:
    start = time.perf_counter_ns()
    futures = [
        executor.submit(_timed, lambda value=value: _one_transform(value, x, y, validity))
        for value in transformers
    ]
    completed = [future.result() for future in futures]
    wall = (time.perf_counter_ns() - start) / 1_000_000.0
    return wall, [item[0] for item in completed], [item[1] for item in completed]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=65_536)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--planning-samples", type=int, default=9)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if min(args.rows, args.workers, args.warmups, args.samples, args.planning_samples) <= 0:
        raise SystemExit("rows, workers, warmups, samples, and planning-samples must be positive")

    import numpy as np
    import pyproj

    import cugeo.proj
    from cugeo.proj._ffi.library import _library_path

    pyproj.network.set_network_enabled(False)

    generator = np.random.default_rng(SEED)
    x = generator.uniform(0.1, 5.9, args.rows).astype(np.float64)
    y = generator.uniform(0.1, 83.9, args.rows).astype(np.float64)
    validity = np.ones(args.rows, dtype=np.bool_)
    x[::97] = np.nan
    y[1::89] = 84.5
    validity[2::101] = False

    planning_ms: list[float] = []
    for _ in range(args.planning_samples):
        elapsed, temporary = _timed(lambda: cugeo.proj.Transformer.from_crs(4326, 32631))
        planning_ms.append(elapsed)
        temporary.close()

    rss_before = _rss_bytes()
    shared = cugeo.proj.Transformer.from_crs(4326, 32631)
    rss_shared = _rss_bytes()
    per_worker = [cugeo.proj.Transformer.from_crs(4326, 32631) for _ in range(args.workers)]
    rss_pool = _rss_bytes()

    baseline = _one_transform(shared, x, y, validity)
    expected_fingerprint = _fingerprint(*baseline)
    oracle = pyproj.Transformer.from_crs(4326, 32631, always_xy=True)
    oracle_x, oracle_y = oracle.transform(x, y)
    ok = baseline[2] == 0
    maximum_oracle_error = float(
        np.max(np.hypot(baseline[0][ok] - oracle_x[ok], baseline[1][ok] - oracle_y[ok]))
    )
    if maximum_oracle_error > 1.0e-6:
        raise BenchmarkError(
            f"host output exceeds one-micrometre oracle contract: {maximum_oracle_error}"
        )

    single_samples: list[float] = []
    for index in range(args.warmups + args.samples):
        elapsed, output = _timed(lambda: _one_transform(shared, x, y, validity))
        if _fingerprint(*output) != expected_fingerprint:
            raise BenchmarkError("shared-plan output fingerprint changed")
        if index >= args.warmups:
            single_samples.append(elapsed)

    shared_wall: list[float] = []
    shared_calls: list[float] = []
    pool_wall: list[float] = []
    pool_calls: list[float] = []
    round_order: list[list[str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index in range(args.warmups + args.samples):
            order = ["shared-plan", "per-worker-plan"]
            if index % 2:
                order.reverse()
            for design in order:
                transformers = [shared] * args.workers if design == "shared-plan" else per_worker
                wall, calls, outputs = _thread_round(
                    executor, transformers, x, y, validity
                )
                if any(_fingerprint(*output) != expected_fingerprint for output in outputs):
                    raise BenchmarkError(f"{design} output fingerprint changed")
                if index >= args.warmups:
                    if design == "shared-plan":
                        shared_wall.append(wall)
                        shared_calls.extend(calls)
                    else:
                        pool_wall.append(wall)
                        pool_calls.extend(calls)
            if index >= args.warmups:
                round_order.append(order)

    for transformer in per_worker:
        transformer.close()
    shared.close()

    shared_median = statistics.median(shared_wall)
    pool_median = statistics.median(pool_wall)
    single_median = statistics.median(single_samples)
    paired_ratios = [shared_value / pool_value for shared_value, pool_value in zip(shared_wall, pool_wall)]
    record = {
        "schema": "cugeo.proj.host-proj-concurrency-development.v1",
        "status": "development-only",
        "identity": {
            "git_head": _git(["rev-parse", "HEAD"]),
            "git_status": _git(["status", "--short"]),
            "library": {
                "path": str(_library_path().resolve()),
                "sha256": _sha256(_library_path()),
            },
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyproj": pyproj.__version__,
            "proj": pyproj.proj_version_str,
            "cpu_governor": _file_text(pathlib.Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")),
        },
        "configuration": {
            "operation": "EPSG:4326 to EPSG:32631",
            "rows_per_call": args.rows,
            "workers": args.workers,
            "warmups": args.warmups,
            "samples": args.samples,
            "planning_samples": args.planning_samples,
            "seed": SEED,
            "dtype": "float64",
            "layout": "contiguous structure-of-arrays",
            "timed_boundary": "public host transform call including mutex wait and output allocation",
            "planning_included": False,
            "corpus": {
                "longitude_degrees": [0.1, 5.9],
                "latitude_degrees": [0.1, 83.9],
                "invalid_x_stride": 97,
                "out_of_domain_y_stride": 89,
                "null_validity_stride": 101,
            },
        },
        "correctness": {
            "oracle": "independent pyproj/PROJ transform with network disabled by default",
            "maximum_oracle_error_metres": maximum_oracle_error,
            "tolerance_metres": 1.0e-6,
            "output_status_fingerprint": expected_fingerprint,
            "status_counts": {
                str(code): int(np.count_nonzero(baseline[2] == code)) for code in range(5)
            },
            "all_design_fingerprints_exact": True,
        },
        "planning": _summary(planning_ms),
        "memory": {
            "metric": "Linux resident set size snapshots",
            "rss_before_plans_bytes": rss_before,
            "rss_with_shared_plan_bytes": rss_shared,
            "rss_with_shared_and_per_worker_plans_bytes": rss_pool,
            "shared_plan_increment_bytes": None if None in (rss_before, rss_shared) else rss_shared - rss_before,
            "per_worker_plans_additional_increment_bytes": None if None in (rss_shared, rss_pool) else rss_pool - rss_shared,
        },
        "single_thread": _summary(single_samples),
        "multi_thread": {
            "round_order": round_order,
            "shared_plan": {
                "wall": _summary(shared_wall),
                "individual_calls": _summary(shared_calls),
                "median_rows_per_second": args.rows * args.workers * 1000.0 / shared_median,
                "contention_amplification_vs_single_call": statistics.median(shared_calls) / single_median,
            },
            "per_worker_plan": {
                "wall": _summary(pool_wall),
                "individual_calls": _summary(pool_calls),
                "median_rows_per_second": args.rows * args.workers * 1000.0 / pool_median,
                "contention_amplification_vs_single_call": statistics.median(pool_calls) / single_median,
            },
            "per_worker_throughput_ratio": shared_median / pool_median,
            "paired_per_worker_throughput_ratios": {
                "samples": len(paired_ratios),
                "raw": paired_ratios,
                "median": float(statistics.median(paired_ratios)),
                "p95": _nearest_rank_percentile(paired_ratios, 0.95),
            },
            "paired_rounds_faster": sum(value > 1.0 for value in paired_ratios),
        },
    }
    output = prepare_output(args.output)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "per_worker_throughput_ratio": shared_median / pool_median}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
