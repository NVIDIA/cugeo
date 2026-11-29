#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure open/sample/stream completion/close under exclusive GPU admission.

Run each workload in a fresh process through gpu_run --exclusive --quiet.
Inputs are caller-selected admitted rasters; no benchmark-specific route is used.
Output is JSON on stdout. Unknown foreign peaks remain null, not zero.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--workload", choices=("sparse", "clustered", "repeated", "diagonal"), required=True)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    if args.points < 1 or args.repetitions < 2:
        parser.error("positive points and at least two repetitions required")
    import cupy as cp
    import rasterio
    import cugeo.raster as raster
    from cugeo.raster.io._point_sampling import _submit

    rng = np.random.default_rng(1783)
    with rasterio.open(args.source) as reference:
        rows = rng.integers(0, reference.height, args.points) + .5
        columns = rng.integers(0, reference.width, args.points) + .5
        if args.workload == "clustered":
            rows = reference.height // 2 + rng.uniform(0, min(8, reference.height / 4), args.points)
            columns = reference.width // 2 + rng.uniform(0, min(8, reference.width / 4), args.points)
        elif args.workload == "repeated":
            rows[:] = reference.height // 2 + .5
            columns[:] = reference.width // 2 + .5
        elif args.workload == "diagonal":
            rows = np.linspace(.5, reference.height - .5, args.points)
            columns = np.linspace(reference.width - .5, .5, args.points)
        a, b, c, d, e, f, *_ = reference.transform
        points = np.column_stack((a*columns + b*rows + c, d*columns + e*rows + f))
        indexes = [reference.count, 1, reference.count]
        expected = np.asarray(list(reference.sample(points, indexes=indexes)))
        fixture = {"path": str(args.source), "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
            "shape": [reference.count, reference.height, reference.width], "dtype": reference.dtypes,
            "blocks": reference.block_shapes, "compression": str(reference.compression),
            "nodata": reference.nodatavals, "crs": str(reference.crs), "transform": list(reference.transform)}
    times = []
    with cp.cuda.Stream(non_blocking=True) as stream:
        coordinates = cp.asarray(points)
        for _ in range(args.repetitions):
            start = time.perf_counter_ns()
            with raster.open(args.source) as source:
                output = source.sample(coordinates, indexes=indexes, stream=stream)
                stream.synchronize()
            times.append((time.perf_counter_ns() - start) / 1e6)
            np.testing.assert_array_equal(cp.asnumpy(output), expected)
        with raster.open(args.source) as source:
            output, pending = _submit(source, coordinates, indexes, False, stream)
            try:
                pending.wait()
                costs = pending.receipt()
                np.testing.assert_array_equal(cp.asnumpy(output), expected)
            finally:
                pending.close()
    print(json.dumps({"source": fixture, "workload": args.workload, "points": args.points,
        "indexes": indexes, "seed": 1783, "coordinate_dtype": "float64", "streams": 1,
        "boundary": "open + output allocation + native classification/planning/decode/gather + stream synchronize + reader close; excludes coordinate upload and validation export",
        "cache": "uncontrolled OS cache; first observed call and subsequent calls; fresh reader per repetition; shared codec pools persist",
        "first_call_ms": times[0], "subsequent_median_ms": statistics.median(times[1:]),
        "subsequent_min_ms": min(times[1:]), "subsequent_max_ms": max(times[1:]),
        "repetitions": len(times), "correctness": "exact Rasterio sample pixels on every run",
        "expected_sha256": hashlib.sha256(expected.tobytes()).hexdigest(), "cost_probe": costs,
        "foreign_codec_allocation_count": None, "foreign_codec_transfer_bytes": None,
        "foreign_device_peak_bytes": None, "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "cupy_pool_used_bytes": cp.get_default_memory_pool().used_bytes(),
        "identity": {"python": platform.python_version(), "numpy": np.__version__, "cupy": cp.__version__,
            "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
            "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem", "--format=csv"], text=True),
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dirty": subprocess.check_output(["git", "status", "--porcelain"], text=True),
            "cargo_lock_sha256": hashlib.sha256((Path(__file__).resolve().parents[1] / "Cargo.lock").read_bytes()).hexdigest()}}, indent=2))


if __name__ == "__main__":
    main()
