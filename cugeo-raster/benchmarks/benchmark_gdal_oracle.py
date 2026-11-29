#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure the external GDAL oracle; this is not a cugeo-raster runtime backend."""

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

try:
    from osgeo import gdal
except ImportError as error:
    raise SystemExit(
        "the test-only GDAL Python binding is required for this oracle benchmark"
    ) from error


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


def summary(warmup: int, durations: list[float]) -> dict[str, Any]:
    return {
        "warmup_iterations": warmup,
        "iterations": len(durations),
        "seconds": durations,
        "median_seconds": statistics.median(durations),
        "minimum_seconds": min(durations),
    }


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def fnv1a64(array: np.ndarray) -> str:
    value = 0xCBF29CE484222325
    for byte in memoryview(np.ascontiguousarray(array)).cast("B"):
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def peak_rss_bytes() -> int:
    multiplier = 1024 if sys.platform.startswith("linux") else 1
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier


def open_gtiff(path: pathlib.Path) -> Any:
    dataset = gdal.OpenEx(
        str(path),
        gdal.OF_RASTER | gdal.OF_READONLY,
        allowed_drivers=["GTiff"],
    )
    if dataset is None:
        raise RuntimeError(f"GDAL oracle could not open {path}")
    return dataset


def parse_window(value: str) -> tuple[int, int, int, int]:
    try:
        window = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("window values must be integers") from error
    if len(window) != 4 or min(window) < 0 or window[2] == 0 or window[3] == 0:
        raise argparse.ArgumentTypeError("window must be x,y,width,height with positive extent")
    return window  # type: ignore[return-value]


def metadata(dataset: Any) -> dict[str, Any]:
    first_band = dataset.GetRasterBand(1)
    return {
        "width": dataset.RasterXSize,
        "height": dataset.RasterYSize,
        "bands": dataset.RasterCount,
        "dtype": gdal.GetDataTypeName(first_band.DataType),
        "driver": dataset.GetDriver().ShortName,
        "transform": list(dataset.GetGeoTransform(can_return_null=True) or []),
        "projection_wkt": dataset.GetProjectionRef(),
        "block_size": list(first_band.GetBlockSize()),
        "source_interleave": dataset.GetMetadataItem("INTERLEAVE", "IMAGE_STRUCTURE"),
    }


def read_interleaved(
    dataset: Any,
    destination: np.ndarray | None = None,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    x, y, width, height = window or (
        0,
        0,
        dataset.RasterXSize,
        dataset.RasterYSize,
    )
    pixels = dataset.ReadAsArray(
        xoff=x,
        yoff=y,
        xsize=width,
        ysize=height,
        buf_obj=destination,
        interleave="pixel",
    )
    if pixels is None:
        raise RuntimeError("GDAL oracle read failed")
    return pixels


def main() -> None:
    gdal.UseExceptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--window", type=parse_window)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--cache-max-bytes",
        type=int,
        help="set GDAL's process-global decoded block-cache limit explicitly",
    )
    parser.add_argument(
        "--reuse-output",
        action="store_true",
        help="allocate the destination once outside the timed region",
    )
    arguments = parser.parse_args()
    if arguments.iterations < 1:
        parser.error("--iterations must be positive")
    if arguments.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if arguments.cache_max_bytes is not None and arguments.cache_max_bytes < 0:
        parser.error("--cache-max-bytes must be nonnegative")

    if arguments.cache_max_bytes is not None:
        gdal.SetCacheMax(arguments.cache_max_bytes)

    dataset = open_gtiff(arguments.path)
    info = metadata(dataset)
    if arguments.window is None:
        output_width, output_height = dataset.RasterXSize, dataset.RasterYSize
    else:
        x, y, output_width, output_height = arguments.window
        if x + output_width > dataset.RasterXSize or y + output_height > dataset.RasterYSize:
            parser.error("--window exceeds the source image")
    dtype = {
        gdal.GDT_Byte: np.uint8,
        gdal.GDT_UInt16: np.uint16,
        gdal.GDT_Float32: np.float32,
    }.get(dataset.GetRasterBand(1).DataType)
    if dtype is None:
        raise RuntimeError("oracle benchmark supports only UInt8, UInt16, and Float32")
    shape = (
        (output_height, output_width)
        if dataset.RasterCount == 1
        else (output_height, output_width, dataset.RasterCount)
    )
    destination = np.empty(shape, dtype=dtype) if arguments.reuse_output else None
    pixels, durations = measure(
        arguments.warmup,
        arguments.iterations,
        lambda: read_interleaved(dataset, destination, arguments.window),
    )
    timing = summary(arguments.warmup, durations)
    decoded_bytes = pixels.nbytes
    report = {
        "schema_version": 1,
        "role": "external-correctness-and-performance-oracle",
        "path": str(arguments.path),
        "platform": sys.platform,
        "metadata": info,
        "read": {
            **timing,
            "decoded_bytes": decoded_bytes,
            "best_decoded_gib_per_second": decoded_bytes
            / timing["minimum_seconds"]
            / (1024**3),
            "sha256": digest(pixels),
            "fnv1a64_le_v1": fnv1a64(pixels),
            "process_peak_rss_bytes": peak_rss_bytes(),
            "backend": "external-gdal-oracle",
            "residency": "host",
            "output_layout": "pixel-interleaved",
            "output_strides": list(pixels.strides),
            "allocation_in_timing": not arguments.reuse_output,
            "decoded_block_cache_max_bytes": gdal.GetCacheMax(),
            "decoded_block_cache_used_bytes": gdal.GetCacheUsed(),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
