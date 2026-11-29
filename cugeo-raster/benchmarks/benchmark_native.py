#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure cugeo-raster's native TIFF host reader with machine-readable output."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import resource
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np

import cugeo.raster


def measure(
    warmup: int, iterations: int, operation: Callable[[], Any]
) -> tuple[Any, list[float]]:
    for _ in range(warmup):
        operation()
    durations = []
    result = None
    for _ in range(iterations):
        started = time.perf_counter()
        result = operation()
        durations.append(time.perf_counter() - started)
    return result, durations


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def peak_rss_bytes() -> int:
    multiplier = 1024 if sys.platform.startswith("linux") else 1
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier


def parse_window(value: str) -> cugeo.raster.windows.Window:
    try:
        window = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("window values must be integers") from error
    if len(window) != 4 or min(window) < 0 or window[2] == 0 or window[3] == 0:
        raise argparse.ArgumentTypeError("window must be x,y,width,height with positive extent")
    return cugeo.raster.windows.Window(*window)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--window", type=parse_window)
    parser.add_argument("--image", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--cache-bytes",
        type=int,
        default=0,
        help="explicit byte capacity for the encoded-chunk LRU (default: disabled)",
    )
    parser.add_argument(
        "--reuse-output",
        action="store_true",
        help="allocate the destination once outside the timed region",
    )
    arguments = parser.parse_args()
    if arguments.image < 0:
        parser.error("--image must be nonnegative")
    if arguments.iterations < 1:
        parser.error("--iterations must be positive")
    if arguments.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if arguments.cache_bytes < 0:
        parser.error("--cache-bytes must be nonnegative")

    with cugeo.raster.lowlevel.RasterSource(
        arguments.path, cache_bytes=arguments.cache_bytes
    ) as source:
        initial_plan = source.plan_read(arguments.window, image=arguments.image)
        image_info = source.info["images"][arguments.image]
        if arguments.window is None:
            output_height, output_width = image_info["height"], image_info["width"]
        else:
            output_width, output_height = arguments.window.width, arguments.window.height
        shape = (
            (output_height, output_width)
            if image_info["bands"] == 1
            else (output_height, output_width, image_info["bands"])
        )
        destination = (
            np.empty(shape, dtype=image_info["dtype"])
            if arguments.reuse_output
            else None
        )
        if destination is not None:
            operation = lambda: source.read_into(
                destination, arguments.window, image=arguments.image
            )
        else:
            operation = lambda: source.read(arguments.window, image=arguments.image)
        pixels, durations = measure(
            arguments.warmup,
            arguments.iterations,
            operation,
        )
        info = source.refresh_info()
        plan = source.plan_read(arguments.window, image=arguments.image)
    minimum = min(durations)
    decoded_bytes = pixels.nbytes
    report = {
        "schema_version": 1,
        "role": "cugeo-raster-native-performance",
        "path": str(arguments.path),
        "platform": sys.platform,
        "metadata": info,
        "initial_plan": initial_plan,
        "plan": plan,
        "read": {
            "warmup_iterations": arguments.warmup,
            "iterations": arguments.iterations,
            "seconds": durations,
            "median_seconds": statistics.median(durations),
            "minimum_seconds": minimum,
            "decoded_bytes": decoded_bytes,
            "best_decoded_gib_per_second": decoded_bytes / minimum / (1024**3),
            "sha256": digest(pixels),
            "process_peak_rss_bytes": peak_rss_bytes(),
            "backend": plan["backend"],
            "residency": plan["output_residency"],
            "output_layout": "pixel-interleaved",
            "output_strides": list(pixels.strides),
            "allocation_in_timing": not arguments.reuse_output,
            "cache_policy": (
                "os-page-cache-only"
                if arguments.cache_bytes == 0
                else "os-page-cache-plus-byte-bounded-chunk-lru"
            ),
            "chunk_cache_capacity_bytes": arguments.cache_bytes,
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
